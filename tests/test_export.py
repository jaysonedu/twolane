import csv
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient

from twolane.export import recommendation_csv, recommendation_json
from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_export_helpers_write_ranked_rows() -> None:
    payload = {
        "user_id": 1,
        "k": 2,
        "genre": "",
        "strategy": "ranked",
        "cold_start": False,
        "items": [
            {
                "item_id": 7,
                "title": "Paper Lanterns",
                "year": 2018,
                "genres": "Drama|Thriller",
                "match_percent": 61,
                "why": "Shares Drama.",
            }
        ],
    }
    parsed = json.loads(recommendation_json(payload))
    assert parsed["items"][0]["title"] == "Paper Lanterns"
    assert parsed["items"][0]["rank"] == 1
    rows = list(csv.reader(io.StringIO(recommendation_csv(payload))))
    assert rows[0][0] == "rank"
    assert rows[1][2] == "Paper Lanterns"


def test_export_endpoint_json_csv_and_bad_format(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    train_all(artifacts_dir=artifacts, epochs=1)
    reset_service(
        RecommenderService(
            artifacts_dir=artifacts,
            feedback_path=artifacts / "feedback.jsonl",
            history_path=artifacts / "recommendation_history.jsonl",
        )
    )
    try:
        with TestClient(app) as client:
            home = client.get("/")
            assert "Export JSON" in home.text
            assert "Export CSV" in home.text

            ranked = client.get("/recommend", params={"user_id": 1, "k": 3}).json()
            exported = client.get("/recommend/export", params={"user_id": 1, "k": 3, "format": "json"})
            assert exported.status_code == 200
            assert "attachment" in exported.headers.get("content-disposition", "")
            body = exported.json()
            assert [item["item_id"] for item in body["items"]] == [item["item_id"] for item in ranked["items"]]
            assert body["items"][0]["rank"] == 1

            csv_response = client.get("/recommend/export", params={"user_id": 1, "k": 3, "format": "csv"})
            assert csv_response.status_code == 200
            assert csv_response.headers["content-type"].startswith("text/csv")
            rows = list(csv.reader(io.StringIO(csv_response.text)))
            assert rows[0] == ["rank", "item_id", "title", "year", "genres", "match_percent", "why"]
            assert len(rows) == 4
            assert rows[1][2] == ranked["items"][0]["title"]

            bad = client.get("/recommend/export", params={"user_id": 1, "k": 3, "format": "xml"})
            assert bad.status_code == 400
    finally:
        reset_service(None)
