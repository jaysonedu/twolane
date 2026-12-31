from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_compare_two_known_users_and_a_cold_user(tmp_path: Path) -> None:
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
            assert "Compare two users" in home.text
            assert "compareUsers" in home.text

            response = client.get("/compare", params={"left_user_id": 1, "right_user_id": 2, "k": 5})
            assert response.status_code == 200
            body = response.json()
            assert body["left"]["user_id"] == 1
            assert body["right"]["user_id"] == 2
            assert body["same_user"] is False
            assert len(body["left"]["items"]) == 5
            assert len(body["right"]["items"]) == 5
            assert 0.0 <= body["genre_overlap"] <= 1.0
            shared_ids = {item["item_id"] for item in body["shared_recommendations"]}
            left_ids = {item["item_id"] for item in body["left"]["items"]}
            right_ids = {item["item_id"] for item in body["right"]["items"]}
            assert shared_ids == left_ids & right_ids

            same = client.get("/compare", params={"left_user_id": 1, "right_user_id": 1, "k": 4}).json()
            assert same["same_user"] is True
            assert [item["item_id"] for item in same["left"]["items"]] == [
                item["item_id"] for item in same["right"]["items"]
            ]
            assert len(same["shared_recommendations"]) == 4

            cold = client.get("/compare", params={"left_user_id": 1, "right_user_id": 9999, "k": 3}).json()
            assert cold["right"]["cold_start"] is True
            assert cold["shared_history"] == []
    finally:
        reset_service(None)
