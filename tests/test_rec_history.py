from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.rec_history import RecommendationHistory
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_history_store_keeps_newest_lists_first(tmp_path: Path) -> None:
    store = RecommendationHistory(tmp_path / "recommendation_history.jsonl")
    store.record(
        {
            "user_id": 4,
            "k": 2,
            "genre": "",
            "strategy": "ranked",
            "cold_start": False,
            "items": [{"item_id": 1, "title": "First"}, {"item_id": 2, "title": "Second"}],
        },
        timestamp=10,
    )
    store.record(
        {
            "user_id": 4,
            "k": 1,
            "genre": "Drama",
            "strategy": "ranked",
            "cold_start": False,
            "items": [{"item_id": 3, "title": "Later"}],
        },
        timestamp=20,
    )
    store.record(
        {
            "user_id": 5,
            "k": 1,
            "items": [{"item_id": 9, "title": "Other user"}],
        },
        timestamp=30,
    )
    rows = store.for_user(4, limit=8)
    assert [row["titles"] for row in rows] == [["Later"], ["First", "Second"]]
    assert rows[0]["genre"] == "Drama"


def test_recommend_records_history_for_the_requested_user(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    train_all(artifacts_dir=artifacts, epochs=1)
    reset_service(
        RecommenderService(
            artifacts_dir=artifacts,
            feedback_path=artifacts / "feedback.jsonl",
            history_path=artifacts / "recommendation_history.jsonl",
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert "Recommendation history" in home.text
            assert "recommendationHistoryCard" in home.text

            served = client.get("/recommend", params={"user_id": 1, "k": 3}).json()
            listed = client.get("/users/1/recommendations", params={"limit": 4})
            assert listed.status_code == 200
            body = listed.json()
            assert body["user_id"] == 1
            assert body["recommendations"]
            latest = body["recommendations"][0]
            assert latest["item_ids"] == [item["item_id"] for item in served["items"]]
            assert latest["titles"] == [item["title"] for item in served["items"]]
            assert latest["k"] == 3
            assert latest["strategy"] == served["strategy"]

            other = client.get("/users/2/recommendations").json()
            assert all(row["user_id"] == 2 for row in other["recommendations"])
    finally:
        reset_service(None)
