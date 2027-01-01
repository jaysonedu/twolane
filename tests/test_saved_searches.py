from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.searches import SavedSearchStore
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_saved_search_store_replaces_duplicate_and_reloads(tmp_path: Path) -> None:
    path = tmp_path / "saved_searches.json"
    store = SavedSearchStore(path, limit=3)
    first = store.save(1, query="lantern", timestamp=10)
    store.save(1, query="paper", timestamp=11)
    again = store.save(1, query="lantern", timestamp=12)
    assert again["search_id"] != first["search_id"]
    assert [row["query"] for row in store.for_user(1)] == ["lantern", "paper"]
    store.save(1, genre="Drama", sort="title", timestamp=13)
    store.save(1, query="opera", timestamp=14)
    assert [row.get("query") or row.get("genre") for row in store.for_user(1)] == ["opera", "Drama", "lantern"]
    reloaded = SavedSearchStore(path, limit=3)
    assert [row["search_id"] for row in reloaded.for_user(1)] == [row["search_id"] for row in store.for_user(1)]
    with pytest.raises(ValueError, match="query or genre"):
        store.save(1, query="  ")
    with pytest.raises(ValueError, match="title, year, or genre"):
        store.save(1, query="lantern", sort="score")


def test_saved_catalog_search_can_run_again(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    train_all(artifacts_dir=artifacts, epochs=1)
    reset_service(
        RecommenderService(
            artifacts_dir=artifacts,
            feedback_path=artifacts / "feedback.jsonl",
            history_path=artifacts / "recommendation_history.jsonl",
            watchlist_path=artifacts / "watchlist.jsonl",
            taste_path=artifacts / "taste.json",
            cold_start_path=artifacts / "cold_start.json",
            notes_path=artifacts / "notes.json",
            recent_path=artifacts / "recent.json",
            searches_path=artifacts / "saved_searches.json",
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "Saved searches" in home.text
            assert "Save search" in home.text
            assert "loadSavedSearches" in home.text
            assert "runSavedSearch" in home.text

            empty = client.get("/users/1/saved-searches")
            assert empty.status_code == 200
            assert empty.json()["items"] == []

            before = client.get("/recommend", params={"user_id": 1, "k": 6}).json()
            before_ids = [item["item_id"] for item in before["items"]]

            saved = client.post(
                "/users/1/saved-searches",
                json={"query": "lantern", "genre": "", "sort": ""},
            )
            assert saved.status_code == 200
            search_id = saved.json()["search"]["search_id"]
            assert saved.json()["search"]["query"] == "lantern"

            listed = client.get("/users/1/saved-searches").json()
            assert listed["n"] == 1
            assert listed["items"][0]["query"] == "lantern"

            ran = client.post(f"/users/1/saved-searches/{search_id}/run", params={"limit": 8})
            assert ran.status_code == 200
            body = ran.json()
            assert body["search"]["query"] == "lantern"
            assert [item["title"] for item in body["page"]["items"]] == ["Lantern District", "Paper Lanterns"]

            after = client.get("/recommend", params={"user_id": 1, "k": 6}).json()
            assert [item["item_id"] for item in after["items"]] == before_ids

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]

            missing = client.post("/users/1/saved-searches/999/run")
            assert missing.status_code == 404
            blank = client.post("/users/1/saved-searches", json={"query": "", "genre": ""})
            assert blank.status_code == 400

            dropped = client.delete(f"/users/1/saved-searches/{search_id}")
            assert dropped.status_code == 200
            assert dropped.json()["items"] == []
    finally:
        reset_service(None)
