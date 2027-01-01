from pathlib import Path

from fastapi.testclient import TestClient

from twolane.catalog import genre_browse, search_catalog
from twolane.data import load_sample
from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_genre_browse_counts_sample_titles() -> None:
    items = load_sample().items
    payload = genre_browse(items)
    assert payload["n_genres"] >= 1
    by_name = {row["genre"]: row["n_titles"] for row in payload["genres"]}
    assert by_name["Drama"] >= 1
    drama = search_catalog(items, genre="Drama", limit=50)
    assert drama["total"] == by_name["Drama"]
    for row in drama["items"]:
        assert "Drama" in row["genres"].split("|")


def test_catalog_genre_browse_endpoint_and_page(tmp_path: Path) -> None:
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
            assert "catalog-genres" in home.text
            assert "data-catalog-genre" in home.text
            assert "Browse genre" in home.text
            assert "renderCatalogGenreBrowse" in home.text

            browse = client.get("/catalog/genres")
            assert browse.status_code == 200
            body = browse.json()
            assert body["n_genres"] == len(body["genres"])
            drama = next(row for row in body["genres"] if row["genre"] == "Drama")
            assert drama["n_titles"] >= 1

            page = client.get("/catalog", params={"genre": "Drama", "limit": 50}).json()
            assert page["total"] == drama["n_titles"]
            assert page["genre"] == "Drama"
            assert page["items"]
            for row in page["items"]:
                assert "Drama" in row["genres"].split("|")

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    finally:
        reset_service(None)
