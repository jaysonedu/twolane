import json
from pathlib import Path

from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_metrics_page_and_json_stay_separate(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    train_all(artifacts_dir=artifacts, epochs=1)
    (artifacts / "metrics_ranked.json").write_text(
        json.dumps(
            {
                "model": "two-tower+ranker",
                "recall@10": 0.467,
                "ndcg@10": 0.251,
                "coverage@10": 1.0,
                "n_users": 120,
            }
        ),
        encoding="utf-8",
    )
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
            assert "/metrics/view" in home.text

            page = client.get("/metrics/view")
            assert page.status_code == 200
            assert "offline" in page.text
            assert "Recall@10" in page.text
            assert "loadMetricsPage" in page.text

            payload = client.get("/metrics")
            assert payload.status_code == 200
            body = payload.json()
            assert body["offline"]["ranked"]["model"] == "two-tower+ranker"
            assert body["offline"]["ranked"]["recall@10"] == 0.467
            assert "latency" in body
    finally:
        reset_service(None)
