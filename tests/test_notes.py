from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from twolane.notes import TitleNoteStore, normalize_note
from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_title_note_store_saves_and_reloads(tmp_path: Path) -> None:
    path = tmp_path / "notes.json"
    store = TitleNoteStore(path)
    store.put(1, 4, "  weekend rewatch  ", timestamp=10)
    store.put(1, 38, "Lantern District mood", timestamp=11)
    assert store.get(1, 4)["note"] == "weekend rewatch"
    assert [row["item_id"] for row in store.for_user(1)] == [38, 4]
    store.delete(1, 4)
    assert store.get(1, 4) is None
    reloaded = TitleNoteStore(path)
    assert reloaded.get(1, 38)["note"] == "Lantern District mood"
    with pytest.raises(ValueError, match="note text is required"):
        normalize_note("   ")
    with pytest.raises(ValueError, match="at most 180"):
        normalize_note("x" * 181)


def test_title_notes_on_catalog_and_recommended_titles(tmp_path: Path) -> None:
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
            assert "Title notes" in home.text
            assert "data-note" in home.text
            assert "loadNotes" in home.text
            assert "noteEditorRequestId" in home.text

            empty = client.get("/users/1/notes")
            assert empty.status_code == 200
            assert empty.json()["items"] == []

            catalog = client.get("/catalog", params={"q": "lantern", "limit": 8}).json()
            titles = [item["title"] for item in catalog["items"]]
            assert titles == ["Lantern District", "Paper Lanterns"]
            paper_id = next(item["item_id"] for item in catalog["items"] if item["title"] == "Paper Lanterns")

            saved = client.put(f"/users/1/notes/{paper_id}", json={"note": "Keep for a rainy night."})
            assert saved.status_code == 200
            body = saved.json()
            assert body["saved"] is True
            assert body["item"]["title"] == "Paper Lanterns"
            assert body["item"]["note"] == "Keep for a rainy night."

            rec = client.get("/recommend", params={"user_id": 1, "k": 5}).json()
            dispatch_id = rec["items"][0]["item_id"]
            ranked = client.put(f"/users/1/notes/{dispatch_id}", json={"note": "Why this ranked first."})
            assert ranked.status_code == 200

            opened = client.get(f"/users/1/notes/{paper_id}").json()
            assert opened["saved"] is True
            assert opened["note"] == "Keep for a rainy night."

            listed = client.get("/users/1/notes").json()
            listed_ids = [item["item_id"] for item in listed["items"]]
            assert paper_id in listed_ids
            assert dispatch_id in listed_ids

            blank = client.put(f"/users/1/notes/{paper_id}", json={"note": "   "})
            assert blank.status_code == 400
            missing = client.put("/users/1/notes/9999", json={"note": "no such title"})
            assert missing.status_code == 404

            cleared = client.delete(f"/users/1/notes/{paper_id}")
            assert cleared.status_code == 200
            assert paper_id not in [item["item_id"] for item in cleared.json()["items"]]
    finally:
        reset_service(None)
