from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.queue import RecommendationQueueStore
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_queue_store_steps_and_reloads(tmp_path: Path) -> None:
    path = tmp_path / "recommendation_queue.json"
    store = RecommendationQueueStore(path, limit=4)
    saved = store.put(1, [4, 1, 38, 9, 10], k=4, timestamp=10)
    assert saved["item_ids"] == [4, 1, 38, 9]
    assert saved["index"] == 0
    nxt = store.step(1, 1)
    assert nxt["index"] == 1
    store.step(1, 1)
    store.step(1, 1)
    end = store.step(1, 1)
    assert end["index"] == 3
    back = store.step(1, -1)
    assert back["index"] == 2
    reloaded = RecommendationQueueStore(path, limit=4)
    assert reloaded.get(1)["item_ids"] == [4, 1, 38, 9]
    assert reloaded.get(1)["index"] == 2


def test_recommendation_queue_steps_and_records_view(tmp_path: Path) -> None:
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
            queue_path=artifacts / "recommendation_queue.json",
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "Recommendation queue" in home.text
            assert "loadQueue" in home.text
            assert "viewQueueTitle" in home.text
            assert "Mark viewed" in home.text

            empty_recent = client.get("/users/1/recent").json()
            assert empty_recent["items"] == []

            queue = client.get("/users/1/queue", params={"k": 6})
            assert queue.status_code == 200
            body = queue.json()
            assert body["user_id"] == 1
            assert body["n"] == 6
            assert body["position"] == 1
            assert body["current"]["item_id"] == body["items"][0]["item_id"]
            first_id = body["current"]["item_id"]
            first_title = body["current"]["title"]

            nxt = client.post("/users/1/queue/next")
            assert nxt.status_code == 200
            stepped = nxt.json()
            assert stepped["position"] == 2
            assert stepped["current"]["item_id"] == body["items"][1]["item_id"]

            back = client.post("/users/1/queue/back").json()
            assert back["position"] == 1
            assert back["current"]["item_id"] == first_id

            viewed = client.post("/users/1/queue/view")
            assert viewed.status_code == 200
            viewed_body = viewed.json()
            assert viewed_body["ok"] is True
            assert viewed_body["viewed"]["item_id"] == first_id
            assert viewed_body["viewed"]["title"] == first_title

            recent = client.get("/users/1/recent").json()
            assert recent["items"][0]["item_id"] == first_id
            assert recent["items"][0]["title"] == first_title

            held = client.get("/users/1/queue", params={"k": 6}).json()
            assert [item["item_id"] for item in held["items"]] == [item["item_id"] for item in body["items"]]
            assert held["position"] == 1

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    finally:
        reset_service(None)
