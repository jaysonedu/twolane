import pytest
from fastapi.testclient import TestClient

from twolane.group import group_rank, normalize_member_scores, validate_group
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

SCORES = {1: {10: 1.0, 11: 0.6, 12: 0.1, 13: 0.9}, 2: {10: 0.2, 11: 0.5, 12: 0.95}}


def test_aggregations():
    assert group_rank(SCORES, 1, "average")[0][0] == 10
    assert group_rank(SCORES, 1, "least_misery")[0] == (11, 0.5)
    assert group_rank(SCORES, 2, "most_pleasure") == [(10, 1.0), (12, 0.95)]
    assert [i for i, _ in group_rank(SCORES, 5, "fair")] == [10, 12, 11]
    assert normalize_member_scores({1: 0.2, 2: 0.6}) == {1: 0.0, 2: 1.0}
    assert validate_group([3, 1, 3]) == [3, 1]
    with pytest.raises(ValueError):
        validate_group([1, 1])


def test_group_endpoint(client, service):
    service.record_feedback(2, 5, "hide")
    body = client.post("/recommend/group", json={"user_ids": [1, 2, 3], "k": 6}).json()
    assert len(body["items"]) == 6
    excluded = set().union(*(service.seen[u] for u in (1, 2, 3))) | {5}
    assert not excluded & {item["item_id"] for item in body["items"]}
    scores = [item["score"] for item in body["items"]]
    assert scores == sorted(scores, reverse=True)
    first = body["items"][0]
    assert [m["user_id"] for m in first["members"]] == [1, 2, 3]
    assert first["score"] == pytest.approx(sum(m["score"] for m in first["members"]) / 3)
    assert body["min_satisfaction"] == min(m["satisfaction"] for m in body["members"])
    assert service.recommendation_log(1)["recommendations"] == []

    misery = client.post("/recommend/group", json={"user_ids": [1, 2], "aggregation": "least_misery"}).json()
    item = misery["items"][0]
    assert item["score"] == min(m["score"] for m in item["members"])
    empty = client.post("/recommend/group", json={"user_ids": [1, 2], "genre": "Nothing"}).json()
    assert empty["items"] == [] and empty["message"]


def test_group_validation(client):
    post = lambda body: client.post("/recommend/group", json=body).status_code
    assert post({"user_ids": [1]}) == 422
    assert post({"user_ids": [1, 1]}) == 400
    assert post({"user_ids": [1, 9999]}) == 404
    assert post({"user_ids": [1, 2], "aggregation": "vote"}) == 400
    assert "recommendForGroup" in client.get("/").text
    assert_lantern(client)
