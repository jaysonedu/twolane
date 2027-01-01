from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_title_detail_returns_catalog_fields_similar_and_actions(tmp_path: Path) -> None:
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
            assert "showTitleDetail" in home.text
            assert "data-open-title" in home.text
            assert "/items/" in home.text
            assert "overflow-wrap: anywhere" in home.text
            assert ".drawer .card-actions { flex-wrap: wrap; }" in home.text

            catalog = client.get("/catalog", params={"q": "lantern", "limit": 8}).json()
            assert [item["title"] for item in catalog["items"]] == ["Lantern District", "Paper Lanterns"]
            paper = next(item for item in catalog["items"] if item["title"] == "Paper Lanterns")

            detail = client.get(f"/items/{paper['item_id']}/detail", params={"k": 5})
            assert detail.status_code == 200
            body = detail.json()
            assert body["item_id"] == paper["item_id"]
            assert body["title"] == "Paper Lanterns"
            assert body["year"] == paper["year"]
            assert body["genres"] == paper["genres"]
            assert "popularity" in body
            assert "mean_rating" in body
            assert "n_train_interactions" in body
            assert body["k"] == 5
            assert len(body["similar"]) == 5
            neighbor_ids = [item["item_id"] for item in body["similar"]]
            assert paper["item_id"] not in neighbor_ids
            assert body["actions"] == [
                "like",
                "hide",
                "save",
                "prefer",
                "seed",
                "note",
                "why",
                "browse_genre",
            ]

            catalog_only = client.get(f"/items/{paper['item_id']}").json()
            assert catalog_only["title"] == "Paper Lanterns"
            assert "similar" not in catalog_only

            missing = client.get("/items/9999/detail")
            assert missing.status_code == 404
    finally:
        reset_service(None)
