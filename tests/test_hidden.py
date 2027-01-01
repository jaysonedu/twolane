from pathlib import Path

from fastapi.testclient import TestClient

from twolane.feedback import FeedbackStore
from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_hidden_events_follow_latest_hide_or_restore(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "feedback.jsonl")
    store.record(1, 10, "hide", timestamp=1)
    store.record(1, 11, "hide", timestamp=2)
    store.record(1, 10, "restore", timestamp=3)
    assert [int(event["item_id"]) for event in store.hidden_events(1)] == [11]
    store.record(1, 11, "like", timestamp=4)
    assert store.hidden_events(1) == []
    assert store.blocked_items(1) == set()


def test_list_hidden_titles_and_restore_one(tmp_path: Path) -> None:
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
            assert "Hidden titles" in home.text
            assert "data-restore" in home.text
            assert "loadHidden" in home.text

            empty = client.get("/users/2/hidden")
            assert empty.status_code == 200
            assert empty.json()["items"] == []

            first = client.get("/recommend", params={"user_id": 2, "k": 6}).json()
            target = first["items"][0]
            hidden_id = target["item_id"]
            posted = client.post("/feedback", json={"user_id": 2, "item_id": hidden_id, "event": "hide"})
            assert posted.status_code == 200
            assert posted.json()["blocked"] is True

            listed = client.get("/users/2/hidden").json()
            assert listed["n"] == 1
            assert listed["items"][0]["item_id"] == hidden_id
            assert listed["items"][0]["title"] == target["title"]

            blocked = client.get("/recommend", params={"user_id": 2, "k": 6}).json()
            blocked_ids = [item["item_id"] for item in blocked["items"] + blocked["candidates"] + blocked["baseline"]]
            assert hidden_id not in blocked_ids

            restored = client.post(f"/users/2/hidden/{hidden_id}/restore")
            assert restored.status_code == 200
            body = restored.json()
            assert body["restored"] is True
            assert body["blocked"] is False
            assert hidden_id not in [item["item_id"] for item in body["items"]]

            later = client.get("/recommend", params={"user_id": 2, "k": 20}).json()
            later_ids = [item["item_id"] for item in later["items"] + later["candidates"] + later["baseline"]]
            assert hidden_id in later_ids

            again = client.post(f"/users/2/hidden/{hidden_id}/restore")
            assert again.status_code == 400
            missing = client.post("/users/2/hidden/9999/restore")
            assert missing.status_code == 404

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    finally:
        reset_service(None)
