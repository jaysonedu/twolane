from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService
from twolane.watchlist import WatchlistStore


def test_watchlist_store_add_remove_and_reload(tmp_path: Path) -> None:
    path = tmp_path / "watchlist.jsonl"
    store = WatchlistStore(path)
    store.add(1, 4, timestamp=10)
    store.add(1, 38, timestamp=11)
    store.add(1, 4, timestamp=12)
    assert store.item_ids(1) == [38, 4]
    store.remove(1, 4, timestamp=13)
    assert store.item_ids(1) == [38]
    reloaded = WatchlistStore(path)
    assert reloaded.item_ids(1) == [38]
    assert reloaded.contains(1, 38) is True
    assert reloaded.contains(1, 4) is False


def test_watchlist_save_from_catalog_and_open_later(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    train_all(artifacts_dir=artifacts, epochs=1)
    reset_service(
        RecommenderService(
            artifacts_dir=artifacts,
            feedback_path=artifacts / "feedback.jsonl",
            history_path=artifacts / "recommendation_history.jsonl",
            watchlist_path=artifacts / "watchlist.jsonl",
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "Watchlist" in home.text
            assert 'data-watchlist="add"' in home.text
            assert "loadWatchlist" in home.text

            empty = client.get("/users/1/watchlist")
            assert empty.status_code == 200
            assert empty.json()["items"] == []

            catalog = client.get("/catalog", params={"q": "lantern", "limit": 8}).json()
            titles = [item["title"] for item in catalog["items"]]
            assert titles == ["Lantern District", "Paper Lanterns"]
            paper_id = next(item["item_id"] for item in catalog["items"] if item["title"] == "Paper Lanterns")

            saved = client.post("/watchlist", json={"user_id": 1, "item_id": paper_id})
            assert saved.status_code == 200
            saved_body = saved.json()
            assert saved_body["saved"] is True
            assert saved_body["items"][0]["item_id"] == paper_id
            assert saved_body["items"][0]["title"] == "Paper Lanterns"

            rec = client.get("/recommend", params={"user_id": 1, "k": 5}).json()
            dispatch_id = rec["items"][0]["item_id"]
            if dispatch_id != paper_id:
                client.post("/watchlist", json={"user_id": 1, "item_id": dispatch_id})

            opened = client.get("/users/1/watchlist").json()
            opened_ids = [item["item_id"] for item in opened["items"]]
            assert paper_id in opened_ids
            assert opened["n"] >= 1
            assert all(item["title"] for item in opened["items"])

            removed = client.delete(f"/users/1/watchlist/{paper_id}")
            assert removed.status_code == 200
            assert paper_id not in [item["item_id"] for item in removed.json()["items"]]

            missing = client.post("/watchlist", json={"user_id": 1, "item_id": 9999})
            assert missing.status_code == 404
    finally:
        reset_service(None)
