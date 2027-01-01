from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.recent import RecentlyViewedStore
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_recent_store_moves_reopened_title_to_front(tmp_path: Path) -> None:
    path = tmp_path / "recent.json"
    store = RecentlyViewedStore(path, limit=3)
    store.record(1, 4, timestamp=10)
    store.record(1, 38, timestamp=11)
    store.record(1, 7, timestamp=12)
    store.record(1, 4, timestamp=13)
    assert [row["item_id"] for row in store.for_user(1)] == [4, 7, 38]
    store.record(1, 9, timestamp=14)
    assert [row["item_id"] for row in store.for_user(1)] == [9, 4, 7]
    reloaded = RecentlyViewedStore(path, limit=3)
    assert [row["item_id"] for row in reloaded.for_user(1)] == [9, 4, 7]


def test_recently_viewed_list_can_reopen_a_title(tmp_path: Path) -> None:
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
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "Recently viewed" in home.text
            assert "loadRecent" in home.text
            assert "recordRecentView" in home.text
            assert "Reopen" in home.text

            empty = client.get("/users/1/recent")
            assert empty.status_code == 200
            assert empty.json()["items"] == []

            catalog = client.get("/catalog", params={"q": "lantern", "limit": 8}).json()
            assert [item["title"] for item in catalog["items"]] == ["Lantern District", "Paper Lanterns"]
            paper_id = next(item["item_id"] for item in catalog["items"] if item["title"] == "Paper Lanterns")
            lantern_id = next(item["item_id"] for item in catalog["items"] if item["title"] == "Lantern District")

            opened = client.post(f"/users/1/recent/{paper_id}")
            assert opened.status_code == 200
            assert opened.json()["item"]["title"] == "Paper Lanterns"

            second = client.post(f"/users/1/recent/{lantern_id}")
            assert second.status_code == 200

            listed = client.get("/users/1/recent").json()
            assert [item["title"] for item in listed["items"]] == ["Lantern District", "Paper Lanterns"]

            reopen = client.get(f"/items/{paper_id}/detail")
            assert reopen.status_code == 200
            assert reopen.json()["title"] == "Paper Lanterns"
            recorded = client.post(f"/users/1/recent/{paper_id}")
            assert recorded.status_code == 200
            again = client.get("/users/1/recent").json()
            assert [item["title"] for item in again["items"]] == ["Paper Lanterns", "Lantern District"]

            missing = client.post("/users/1/recent/9999")
            assert missing.status_code == 404
    finally:
        reset_service(None)
