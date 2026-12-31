from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


def test_health_recommend_metrics_and_cold_start(tmp_path) -> None:
    train_all(artifacts_dir=tmp_path, epochs=1)
    reset_service(RecommenderService(artifacts_dir=tmp_path))
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert "twolane" in home.text
    assert "Lane 1" in home.text

    known = client.get("/recommend", params={"user_id": 1, "k": 5})
    assert known.status_code == 200
    body = known.json()
    assert body["cold_start"] is False
    assert len(body["items"]) == 5
    assert "latency_ms" in body

    cold = client.get("/recommend", params={"user_id": 9999, "k": 5})
    assert cold.status_code == 200
    cold_body = cold.json()
    assert cold_body["cold_start"] is True
    assert cold_body["strategy"] == "popularity"
    assert "popularity" in cold_body["message"].lower()

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    latency = metrics.json()["latency"]
    assert latency["count"] >= 2
    assert latency["p50_ms"] >= 0.0
    assert latency["p95_ms"] >= latency["p50_ms"]
    reset_service(None)
