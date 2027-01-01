import pytest
from fastapi.testclient import TestClient

from twolane.diversity import make_similarity, rerank_by_strength, scale_relevance, tradeoff_report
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


def ids(body):
    return [item["item_id"] for item in body["items"]]


def test_strength_trades_relevance_for_diversity():
    genres = {1: "Drama", 2: "Drama", 3: "Comedy"}
    pool = [(1, 0.9), (2, 0.85), (3, 0.5)]
    sim = make_similarity("genre", genres, lambda a, b: None)
    assert scale_relevance([2.0, 4.0]) == [0.0, 1.0]
    assert rerank_by_strength(pool, sim, 2, 0.0) == [1, 2]
    chosen = rerank_by_strength(pool, sim, 2, 0.8)
    assert chosen == [1, 3]
    report = tradeoff_report(pool, chosen, genres, 2)
    assert report["diversity_gain"] == 1.0
    assert report["n_replaced"] == 1
    assert report["relevance_after"] < report["relevance_before"]
    blend = make_similarity("blend", genres, lambda a, b: 0.5)
    assert blend(1, 2) == 0.75


@pytest.mark.parametrize("user_id", [1, 9999])
def test_recommend_matches_sweep(client, service, user_id):
    logged = len(service.recommendation_log(user_id, 40)["recommendations"])
    sweep = client.get("/recommend/diversity-sweep", params={"user_id": user_id, "k": 8, "similarity": "genre"}).json()
    assert len(service.recommendation_log(user_id, 40)["recommendations"]) == logged
    assert [p["strength"] for p in sweep["points"]] == [0.0, 0.25, 0.5, 0.75, 1.0]
    plain = client.get("/recommend", params={"user_id": user_id, "k": 8}).json()
    assert "diversity_report" not in plain
    assert ids(plain) == sweep["points"][0]["item_ids"]
    for point in sweep["points"]:
        params = {"user_id": user_id, "k": 8, "similarity": "genre", "diversity_strength": point["strength"]}
        body = client.get("/recommend", params=params).json()
        assert ids(body) == point["item_ids"]
        assert body["diversity_report"]["n_replaced"] == point["n_replaced"]
        assert body["mmr_lambda"] == pytest.approx(1 - point["strength"])
    assert sweep["points"][-1]["n_replaced"] > 0


def test_export_batch_and_validation(client):
    params = {"user_id": 2, "k": 6, "diversity_strength": 0.6, "similarity": "blend"}
    body = client.get("/recommend", params=params).json()
    assert ids(client.get("/recommend/export", params=params).json()) == ids(body)
    batch = client.post("/recommend/batch", json={"user_ids": [2], "k": 6, "diversity_strength": 0.6, "similarity": "blend"})
    assert ids(batch.json()["results"][0]) == ids(body)
    for path in ("/recommend", "/recommend/export", "/recommend/diversity-sweep"):
        assert client.get(path, params={"user_id": 2, "similarity": "nope"}).status_code == 400
    assert client.get("/recommend", params={"user_id": 2, "diversity_strength": 2}).status_code == 422
    empty = client.get("/recommend", params={"user_id": 2, "genre": "Nothing", "diversity_strength": 0.5}).json()
    assert empty["items"] == [] and empty["diversity_report"]["n_replaced"] == 0
    home = client.get("/").text
    assert "Diversity control" in home and "loadDiversity" in home
    assert_lantern(client)
