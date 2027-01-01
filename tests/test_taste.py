from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService
from twolane.taste import TasteStore


def test_taste_store_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "taste.json"
    store = TasteStore(path)
    store.put(1, ["Comedy", "Comedy", "Romance"], [4, 4, 38], timestamp=20)
    saved = store.get(1)
    assert saved is not None
    assert saved["preferred_genres"] == ["Comedy", "Romance"]
    assert saved["preferred_item_ids"] == [4, 38]
    reloaded = TasteStore(path)
    assert reloaded.get(1)["preferred_genres"] == ["Comedy", "Romance"]


def test_taste_profile_edits_change_recommendations(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    train_all(artifacts_dir=artifacts, epochs=1)
    reset_service(
        RecommenderService(
            artifacts_dir=artifacts,
            feedback_path=artifacts / "feedback.jsonl",
            history_path=artifacts / "recommendation_history.jsonl",
            watchlist_path=artifacts / "watchlist.jsonl",
            taste_path=artifacts / "taste.json",
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert "Taste profile" in home.text
            assert "Save taste" in home.text
            assert "loadTaste" in home.text

            defaults = client.get("/users/1/taste")
            assert defaults.status_code == 200
            body = defaults.json()
            assert body["edited"] is False
            assert "Drama" in body["preferred_genres"]
            assert "Animation" in body["preferred_genres"]
            assert body["preferred_item_ids"] == []

            before = client.get("/recommend", params={"user_id": 1, "k": 8}).json()
            before_ids = [item["item_id"] for item in before["items"]]

            saved = client.put(
                "/users/1/taste",
                json={"preferred_genres": ["Comedy", "Romance"], "preferred_item_ids": [4]},
            )
            assert saved.status_code == 200
            saved_body = saved.json()
            assert saved_body["edited"] is True
            assert saved_body["preferred_genres"] == ["Comedy", "Romance"]
            assert saved_body["preferred_titles"][0]["title"] == "Paper Lanterns"

            profile = client.get("/users/1").json()
            assert "Comedy" in profile["preferred_genres"]
            assert profile["taste_edited"] is True
            assert profile["preferred_item_ids"] == [4]

            after = client.get("/recommend", params={"user_id": 1, "k": 8}).json()
            after_ids = [item["item_id"] for item in after["items"]]
            assert after_ids
            assert 4 not in after_ids
            comedy_explain = client.get("/explain", params={"user_id": 1, "item_id": after_ids[0]}).json()
            factor_names = {factor["name"] for factor in comedy_explain["factors"]}
            assert "preferred_genre" in factor_names or after_ids != before_ids

            bad_genre = client.put("/users/1/taste", json={"preferred_genres": ["Nope"], "preferred_item_ids": []})
            assert bad_genre.status_code == 400
            missing = client.put("/users/1/taste", json={"preferred_genres": ["Comedy"], "preferred_item_ids": [9999]})
            assert missing.status_code == 404

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    finally:
        reset_service(None)
