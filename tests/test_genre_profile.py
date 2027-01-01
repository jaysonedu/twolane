from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

from twolane.features import split_genres
from twolane.pipeline import train_all
from twolane.prepare import load_processed
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_genre_profile_counts_history_and_opens_catalog(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    train_all(artifacts_dir=artifacts, epochs=1)
    tables = load_processed()
    items = tables["items"].set_index("item_id")
    train = tables["train"]
    expected: Counter[str] = Counter()
    history_ids = [int(item_id) for item_id in train.loc[train["user_id"] == 1, "item_id"].tolist()]
    for item_id in history_ids:
        for genre in split_genres(items.loc[item_id, "genres"]):
            expected[genre] += 1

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
            assert "Genre profile" in home.text
            assert "loadGenreProfile" in home.text
            assert "data-history-genre" in home.text
            assert "openCatalogGenre" in home.text

            profile = client.get("/users/1/genre-profile")
            assert profile.status_code == 200
            body = profile.json()
            assert body["user_id"] == 1
            assert body["known"] is True
            assert body["n_history"] == len(set(history_ids))
            assert body["n_genres"] == len(expected)
            by_name = {row["genre"]: row["n_titles"] for row in body["genres"]}
            assert by_name == dict(expected)
            assert body["top_genres"] == body["genres"][:5]
            counts = [row["n_titles"] for row in body["genres"]]
            assert counts == sorted(counts, reverse=True)
            top = body["top_genres"][0]
            assert top["n_titles"] == expected[top["genre"]]
            assert 0.0 < top["share"] <= 1.0

            page = client.get("/catalog", params={"genre": top["genre"], "limit": 50}).json()
            assert page["genre"] == top["genre"]
            assert page["total"] >= 1
            for row in page["items"]:
                assert top["genre"] in row["genres"].split("|")

            unknown = client.get("/users/9999/genre-profile").json()
            assert unknown["known"] is False
            assert unknown["genres"] == []
            assert unknown["top_genres"] == []

            before = client.get("/recommend", params={"user_id": 1, "k": 6}).json()
            before_ids = [item["item_id"] for item in before["items"]]
            after = client.get("/recommend", params={"user_id": 1, "k": 6}).json()
            assert [item["item_id"] for item in after["items"]] == before_ids

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    finally:
        reset_service(None)
