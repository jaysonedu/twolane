import pytest
from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    artifacts = tmp_path_factory.mktemp("artifacts")
    train_all(artifacts_dir=artifacts, epochs=1)
    reset_service(RecommenderService(artifacts_dir=artifacts))
    with TestClient(app) as test_client:
        yield test_client
    reset_service(None)


def test_health_recommend_metrics_and_cold_start(client: TestClient) -> None:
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


def test_user_history_endpoint_and_recommend_payload(client: TestClient) -> None:
    profile = client.get("/users/1")
    assert profile.status_code == 200
    body = profile.json()
    assert body["user_id"] == 1
    assert body["known"] is True
    assert body["history"]
    first = body["history"][0]
    assert {"item_id", "title", "genres", "year", "timestamp"} <= set(first)
    timestamps = [row["timestamp"] for row in body["history"]]
    assert timestamps == sorted(timestamps, reverse=True)

    unknown = client.get("/users/9999")
    assert unknown.status_code == 200
    unknown_body = unknown.json()
    assert unknown_body["known"] is False
    assert unknown_body["history"] == []

    recommend = client.get("/recommend", params={"user_id": 1, "k": 5}).json()
    assert recommend["history"]
    assert recommend["history"][0]["item_id"] == body["history"][0]["item_id"]


def test_display_scores_stay_in_unit_interval(client: TestClient) -> None:
    body = client.get("/recommend", params={"user_id": 1, "k": 8}).json()
    for group in ("candidates", "items", "baseline"):
        assert body[group]
        for item in body[group]:
            assert 0.0 <= float(item["match_score"]) <= 1.0
            assert 0 <= int(item["match_percent"]) <= 100
            assert "raw_score" in item
            if item["lane"] == "retrieval":
                assert item["raw_score"] == item["score"]
                expected = (max(-1.0, min(1.0, float(item["raw_score"]))) + 1.0) / 2.0
                assert abs(float(item["match_score"]) - expected) < 1e-6

    cold = client.get("/recommend", params={"user_id": 9999, "k": 5}).json()
    for item in cold["items"]:
        assert 0.0 <= float(item["match_score"]) <= 1.0
        assert 0 <= int(item["match_percent"]) <= 100


def test_ranked_items_include_why_text(client: TestClient) -> None:
    body = client.get("/recommend", params={"user_id": 1, "k": 5}).json()
    for item in body["items"]:
        why = item["why"]
        assert isinstance(why, str)
        assert why.strip()
        assert why.endswith(".")
        assert "TODO" not in why

    cold = client.get("/recommend", params={"user_id": 9999, "k": 5}).json()
    for item in cold["items"]:
        assert item["why"].strip()
        assert "history" in item["why"].lower()
