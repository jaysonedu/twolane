from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_similar_titles_from_saved_watchlist_title(tmp_path: Path) -> None:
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
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "data-watchlist-similar" in home.text
            assert "showWatchlistSimilar" in home.text
            assert "Watchlist neighbors for" in home.text

            catalog = client.get("/catalog", params={"q": "lantern", "limit": 8}).json()
            titles = [item["title"] for item in catalog["items"]]
            assert titles == ["Lantern District", "Paper Lanterns"]
            paper_id = next(item["item_id"] for item in catalog["items"] if item["title"] == "Paper Lanterns")

            unsaved = client.get(f"/users/1/watchlist/{paper_id}/similar", params={"k": 5})
            assert unsaved.status_code == 404

            saved = client.post("/watchlist", json={"user_id": 1, "item_id": paper_id})
            assert saved.status_code == 200

            similar = client.get(f"/users/1/watchlist/{paper_id}/similar", params={"k": 5})
            assert similar.status_code == 200
            body = similar.json()
            assert body["user_id"] == 1
            assert body["saved"] is True
            assert body["source"] == "watchlist"
            assert body["item_id"] == paper_id
            assert body["seed"]["title"] == "Paper Lanterns"
            assert body["items"]
            neighbor_ids = [item["item_id"] for item in body["items"]]
            assert paper_id not in neighbor_ids
            assert all(item["title"] for item in body["items"])
            assert all(item["lane"] == "similar" for item in body["items"])

            catalog_similar = client.get("/similar", params={"item_id": paper_id, "k": 5}).json()
            assert [item["item_id"] for item in catalog_similar["items"]] == neighbor_ids

            missing = client.get("/users/1/watchlist/9999/similar")
            assert missing.status_code == 404

            client.delete(f"/users/1/watchlist/{paper_id}")
            removed = client.get(f"/users/1/watchlist/{paper_id}/similar")
            assert removed.status_code == 404
    finally:
        reset_service(None)
