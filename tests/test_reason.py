from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_reason_detail_reports_retrieval_and_rank_factors(tmp_path: Path) -> None:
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
            assert "data-reason" in home.text
            assert "showReason" in home.text
            assert "Recommendation reason" in home.text

            rec = client.get("/recommend", params={"user_id": 1, "k": 5}).json()
            item_id = rec["items"][0]["item_id"]
            explained = client.get("/explain", params={"user_id": 1, "item_id": item_id})
            assert explained.status_code == 200
            body = explained.json()
            assert body["item_id"] == item_id
            assert "retrieval" in body
            assert "ranking" in body
            assert body["retrieval"]["in_candidate_pool"] is True
            assert body["retrieval"]["candidate_rank"] >= 1
            assert body["retrieval"]["tower_score"] is not None
            assert body["ranking"]["ranker_score"] is not None
            assert body["ranking"]["genre_overlap"] is not None
            assert 0.0 <= float(body["ranking"]["popularity"]) <= 1.0
            assert body["factors"]
            names = {factor["name"] for factor in body["factors"]}
            assert "tower_match" in names
            assert "ranker_score" in names

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    finally:
        reset_service(None)
