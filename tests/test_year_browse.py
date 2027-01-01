from pathlib import Path

from fastapi.testclient import TestClient

from twolane.catalog import search_catalog, year_browse
from twolane.data import load_sample
from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_year_browse_counts_sample_titles() -> None:
    items = load_sample().items
    payload = year_browse(items)
    assert payload["n_years"] >= 1
    by_year = {int(row["year"]): row["n_titles"] for row in payload["years"]}
    assert by_year[2018] >= 1
    page = search_catalog(items, year_min=2018, year_max=2018, limit=50)
    assert page["total"] == by_year[2018]
    for row in page["items"]:
        assert int(row["year"]) == 2018
    assert [row["year"] for row in payload["years"]] == sorted(by_year, reverse=True)


def test_catalog_year_browse_endpoint_and_page(tmp_path: Path) -> None:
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
            assert "catalog-years" in home.text
            assert "data-catalog-year" in home.text
            assert "renderCatalogYearBrowse" in home.text

            browse = client.get("/catalog/years")
            assert browse.status_code == 200
            body = browse.json()
            assert body["n_years"] == len(body["years"])
            year_2018 = next(row for row in body["years"] if int(row["year"]) == 2018)
            assert year_2018["n_titles"] >= 1

            page = client.get("/catalog", params={"year_min": 2018, "year_max": 2018, "limit": 50}).json()
            assert page["total"] == year_2018["n_titles"]
            assert page["year_min"] == 2018
            assert page["year_max"] == 2018
            assert page["items"]
            for row in page["items"]:
                assert int(row["year"]) == 2018

            before = client.get("/recommend", params={"user_id": 1, "k": 6}).json()
            before_ids = [item["item_id"] for item in before["items"]]
            after = client.get("/recommend", params={"user_id": 1, "k": 6}).json()
            assert [item["item_id"] for item in after["items"]] == before_ids

            lantern = client.get("/catalog", params={"q": "lantern"}).json()
            assert [item["title"] for item in lantern["items"]] == ["Lantern District", "Paper Lanterns"]
    finally:
        reset_service(None)
