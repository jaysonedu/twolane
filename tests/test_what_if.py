import numpy as np
import pytest
from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService
from twolane.whatif import compare_lists, shift_genres, shift_query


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


def ids(items):
    return [item["item_id"] for item in items]


def test_shift_helpers():
    base = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    a = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    r = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    assert shift_genres(base, [a], [r], 0.5).tolist() == [0.5, 0.5, 0.0]
    assert shift_genres(base, [a] * 4, [], 0.5)[1] == 1.0
    q = np.array([1.0, 0.0], dtype=np.float32)
    assert shift_query(q, q, q) is q
    moved = shift_query(q, q, np.array([0.0, 1.0], dtype=np.float32))
    assert np.allclose(moved, [0.0, 1.0])
    diff = compare_lists([1, 2, 3], [3, 1, 4])
    assert diff == {"entered": [4], "dropped": [2], "moves": {3: 2, 1: -1}, "overlap": 2 / 3}


def test_simulation_leaves_state_untouched(client, service):
    plain = ids(client.get("/recommend", params={"user_id": 1, "k": 8}).json()["items"])
    same = client.post("/users/1/what-if", json={"k": 8}).json()
    assert ids(same["before"]) == plain == ids(same["after"])
    assert same["overlap"] == 1.0 and same["query_shift"] == 0.0

    options = client.get("/users/1/what-if").json()
    assert set(ids(options["history"])) == service.seen[1]
    preferred = service._preferred_genres(1)
    add = [i["item_id"] for i in options["available"] if not preferred & set(i["genres"].split("|"))][:3]
    remove = [i["item_id"] for i in options["history"] if preferred & set(i["genres"].split("|"))][:1]
    matrix = service.store.user_genre_matrix.copy()
    seen = set(service.seen[1])
    logged = len(service.recommendation_log(1, 40)["recommendations"])

    body = client.post("/users/1/what-if", json={"add_item_ids": add, "remove_item_ids": remove, "k": 8, "influence": 1.0}).json()
    assert ids(body["before"]) == plain
    assert not set(add) & set(ids(body["after"]))
    assert body["n_history_after"] == len(seen) + len(add) - len(remove)
    assert body["genre_shifts"] and body["query_shift"] > 0
    assert len(body["entered"]) == len(body["dropped"])
    assert body["overlap"] == pytest.approx(1 - len(body["entered"]) / 8)

    assert np.array_equal(matrix, service.store.user_genre_matrix)
    assert service.seen[1] == seen
    assert len(service.recommendation_log(1, 40)["recommendations"]) == logged
    assert ids(client.get("/recommend", params={"user_id": 1, "k": 8}).json()["items"]) == plain


def test_removed_title_can_return(client, service):
    top = client.get("/recommend", params={"user_id": 2, "k": 1}).json()["items"][0]["item_id"]
    service.seen[2].add(top)
    try:
        body = client.post("/users/2/what-if", json={"remove_item_ids": [top], "k": 1, "influence": 0}).json()
        assert ids(body["after"]) == [top] and body["after"][0]["entered"]
    finally:
        service.seen[2].discard(top)


def test_what_if_validation(client, service):
    seen = sorted(service.seen[1])
    unseen = [i for i in service.store.item_ids if i not in service.seen[1]]
    post = lambda body, user=1: client.post(f"/users/{user}/what-if", json=body).status_code
    assert post({}, 9999) == 404
    assert client.get("/users/9999/what-if").status_code == 404
    assert post({"add_item_ids": [99999]}) == 404
    assert post({"add_item_ids": seen[:1]}) == 400
    assert post({"remove_item_ids": unseen[:1]}) == 400
    assert post({"add_item_ids": unseen[:6], "remove_item_ids": seen[:5]}) == 400
    assert "runWhatIf" in client.get("/").text
    assert_lantern(client)
