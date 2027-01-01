from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_compare_two_titles_returns_fields_and_shared_genres(tmp_path: Path) -> None:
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
            assert "Compare two titles" in home.text
            assert "title-compare-run" in home.text
            assert "compareTitles" in home.text
            assert "data-title-compare" in home.text

            paper = client.get("/items/4").json()
            radio = client.get("/items/1").json()
            assert paper["title"] == "Paper Lanterns"
            assert radio["title"] == "Night Shift Radio"

            compared = client.get("/compare/titles", params={"left_item_id": 4, "right_item_id": 1})
            assert compared.status_code == 200
            body = compared.json()
            assert body["left"]["title"] == "Paper Lanterns"
            assert body["right"]["title"] == "Night Shift Radio"
            assert body["left"]["year"] == paper["year"]
            assert body["right"]["genres"] == radio["genres"]
            assert "popularity" in body["left"]
            assert "mean_rating" in body["left"]
            assert "n_train_interactions" in body["left"]
            assert body["shared_genres"] == ["Drama"]
            assert "Thriller" in body["left_only_genres"]
            assert "Sci-Fi" in body["right_only_genres"]
            assert 0.0 < body["genre_overlap"] < 1.0
            assert body["same_title"] is False

            same = client.get("/compare/titles", params={"left_item_id": 4, "right_item_id": 4}).json()
            assert same["same_title"] is True
            assert same["shared_genres"] == ["Drama", "Thriller"]
            assert same["genre_overlap"] == 1.0

            missing = client.get("/compare/titles", params={"left_item_id": 4, "right_item_id": 9999})
            assert missing.status_code == 404

            users = client.get("/compare", params={"left_user_id": 1, "right_user_id": 2, "k": 4})
            assert users.status_code == 200
            assert "left" in users.json()

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    finally:
        reset_service(None)
