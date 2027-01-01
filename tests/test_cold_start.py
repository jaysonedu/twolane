from pathlib import Path

from fastapi.testclient import TestClient

from twolane.cold_start import ColdStartStore
from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_cold_start_store_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "cold_start.json"
    store = ColdStartStore(path)
    store.put(9999, [4, 4, 38], timestamp=9)
    assert store.get(9999) == [4, 38]
    assert ColdStartStore(path).get(9999) == [4, 38]


def test_new_user_picks_titles_and_gets_seeded_recommendations(tmp_path: Path) -> None:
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
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert "Cold start" in home.text
            assert "Seed recommendations" in home.text
            assert "loadColdStart" in home.text

            plain = client.get("/recommend", params={"user_id": 9999, "k": 6}).json()
            assert plain["cold_start"] is True
            assert plain["strategy"] == "popularity"

            catalog = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in catalog["items"]] == ["Lantern District", "Paper Lanterns"]
            seeds = [item["item_id"] for item in catalog["items"]]

            saved = client.post("/users/9999/cold-start", json={"item_ids": seeds})
            assert saved.status_code == 200
            assert saved.json()["item_ids"] == seeds

            seeded = client.get("/recommend", params={"user_id": 9999, "k": 6}).json()
            assert seeded["cold_start"] is True
            assert seeded["strategy"] == "seeded"
            assert seeded["seeded"] is True
            assert seeded["seed_item_ids"] == seeds
            seeded_ids = [item["item_id"] for item in seeded["items"]]
            assert seeded_ids
            assert set(seeded_ids).isdisjoint(set(seeds))
            assert seeded_ids != [item["item_id"] for item in plain["items"]]
            assert all("item-tower" in item["why"] for item in seeded["items"])

            opened = client.get("/users/9999/cold-start").json()
            assert opened["n"] == 2
            assert [item["title"] for item in opened["items"]] == ["Paper Lanterns", "Lantern District"] or set(
                item["title"] for item in opened["items"]
            ) == {"Paper Lanterns", "Lantern District"}

            missing = client.post("/users/8888/cold-start", json={"item_ids": [9999]})
            assert missing.status_code == 404
            empty = client.post("/users/8888/cold-start", json={"item_ids": []})
            assert empty.status_code == 422
    finally:
        reset_service(None)
