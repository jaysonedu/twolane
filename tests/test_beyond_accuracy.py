import json

import pytest
from fastapi.testclient import TestClient

from twolane.beyond_accuracy import beyond_accuracy, gini_at_k, head_items
from twolane.evaluate import evaluate_ranked
from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    artifacts = tmp_path_factory.mktemp("artifacts")
    train_all(artifacts_dir=artifacts, epochs=1)
    return RecommenderService(artifacts_dir=artifacts)


@pytest.fixture(scope="module")
def client(service):
    reset_service(service)
    with TestClient(app) as test_client:
        yield test_client
    reset_service(None)


def assert_lantern(client):
    body = client.get("/catalog", params={"q": "lantern"}).json()
    assert [item["title"] for item in body["items"]] == ["Lantern District", "Paper Lanterns"]


def test_gini_bounds():
    catalog = [1, 2, 3, 4]
    assert gini_at_k({1: [1, 2], 2: [3, 4]}, catalog, 2) == pytest.approx(0.0)
    assert gini_at_k({1: [1], 2: [1]}, catalog, 1) == pytest.approx(0.75)
    assert gini_at_k({}, catalog, 2) == 0.0


def test_beyond_accuracy_values():
    genres = {1: "Drama", 2: "Drama", 3: "Comedy", 4: "Horror", 5: "Action"}
    counts = {1: 10, 2: 4, 3: 2, 4: 2, 5: 2}
    assert head_items(genres, counts) == {1}
    biased = beyond_accuracy({7: [1, 2]}, genres, counts, {7: {2}}, k=2)
    assert biased["coverage"] == pytest.approx(0.4)
    assert biased["tail_coverage"] == pytest.approx(0.25)
    assert biased["diversity"] == 0.0
    assert biased["avg_popularity"] == 7.0
    assert biased["head_share"] == 0.5
    assert biased["popularity_lift"] == pytest.approx(0.75)
    varied = beyond_accuracy({7: [3, 4]}, genres, counts, {7: {1}}, k=2)
    assert varied["diversity"] == 1.0 and varied["popularity_lift"] < 0
    assert beyond_accuracy({}, genres, counts, {}, k=2)["head_share"] == 0.0


def test_endpoint_matches_offline_evaluation(client, service, tmp_path):
    body = client.get("/metrics/beyond-accuracy", params={"k": 10}).json()
    models = {row["model"]: row for row in body["models"]}
    assert set(models) == {"popularity", "two-tower", "two-tower+ranker"}
    assert models["popularity"]["head_share"] > models["two-tower"]["head_share"]
    assert models["popularity"]["gini"] > models["two-tower"]["gini"]
    path = tmp_path / "m.json"
    evaluate_ranked(artifacts_dir=service.artifacts_dir, k=10, output_path=path)
    offline = json.loads(path.read_text())
    ranked = models["two-tower+ranker"]
    assert ranked["recall"] == pytest.approx(offline["recall@10"])
    assert ranked["coverage"] == pytest.approx(offline["coverage@10"])
    sweep = body["diversity_sweep"]
    assert sweep[0]["diversity"] == ranked["diversity"]
    assert sweep[-1]["diversity"] > sweep[0]["diversity"]
    assert service.beyond_accuracy(10) is service.beyond_accuracy(10)
    assert client.get("/metrics/beyond-accuracy", params={"k": 0}).status_code == 422
    assert "loadBeyondAccuracy" in client.get("/metrics/view").text
    assert_lantern(client)
