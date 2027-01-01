from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from twolane.catalog import normalize_catalog_sort, search_catalog
from twolane.data import load_sample
from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_catalog_sort_orders_title_year_and_genre() -> None:
    items = load_sample().items
    by_title = search_catalog(items, sort="title", limit=50)
    titles = [row["title"] for row in by_title["items"]]
    assert titles == sorted(titles, key=str.lower)
    assert by_title["sort"] == "title"

    by_year = search_catalog(items, sort="year", limit=50)
    years = [row["year"] for row in by_year["items"]]
    assert years == sorted(years, reverse=True)
    assert by_year["sort"] == "year"

    by_genre = search_catalog(items, sort="genre", limit=50)
    genres = [str(row["genres"]).split("|")[0] for row in by_genre["items"]]
    assert genres == sorted(genres, key=str.lower)
    assert by_genre["sort"] == "genre"

    lantern = search_catalog(items, query="lantern", limit=10)
    assert [row["title"] for row in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    assert lantern["sort"] == ""

    lantern_title = search_catalog(items, query="lantern", sort="title", limit=10)
    assert sorted(row["title"] for row in lantern_title["items"]) == ["Lantern District", "Paper Lanterns"]
    assert [row["title"] for row in lantern_title["items"]] == ["Lantern District", "Paper Lanterns"]

    with pytest.raises(ValueError, match="title, year, or genre"):
        normalize_catalog_sort("score")


def test_catalog_sort_endpoint_leaves_lanes_unchanged(tmp_path: Path) -> None:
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
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "catalog-sort" in home.text
            assert 'params.set("sort"' in home.text

            before = client.get("/recommend", params={"user_id": 1, "k": 6}).json()
            before_ids = [item["item_id"] for item in before["items"]]

            sorted_page = client.get("/catalog", params={"sort": "title", "limit": 8}).json()
            assert sorted_page["sort"] == "title"
            titles = [item["title"] for item in sorted_page["items"]]
            assert titles == sorted(titles, key=str.lower)

            after = client.get("/recommend", params={"user_id": 1, "k": 6}).json()
            after_ids = [item["item_id"] for item in after["items"]]
            assert after_ids == before_ids

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
            assert lantern["sort"] == ""

            bad = client.get("/catalog", params={"sort": "score"})
            assert bad.status_code == 400
    finally:
        reset_service(None)
