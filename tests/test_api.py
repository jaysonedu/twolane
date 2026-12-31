import pytest
from fastapi.testclient import TestClient

from twolane.pipeline import train_all
from twolane.serve import app, reset_service
from twolane.service import RecommenderService


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    artifacts = tmp_path_factory.mktemp("artifacts")
    train_all(artifacts_dir=artifacts, epochs=1)
    reset_service(
        RecommenderService(
            artifacts_dir=artifacts,
            feedback_path=artifacts / "feedback.jsonl",
        )
    )
    with TestClient(app) as test_client:
        yield test_client
    reset_service(None)


def test_health_recommend_metrics_and_cold_start(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers.get("x-request-id")

    ready = client.get("/ready")
    assert ready.status_code == 200
    ready_body = ready.json()
    assert ready_body["status"] == "ready"
    assert ready_body["checks"]["two_tower"] is True

    home = client.get("/")
    assert home.status_code == 200
    assert "twolane" in home.text
    assert "Lane 1" in home.text
    assert "Recommendation history" in home.text
    assert "pool.slice(0, data.k || k)" in home.text
    assert "Search catalog" in home.text
    assert "diversify" in home.text
    assert "Live feedback" in home.text
    assert "data-feedback" in home.text
    assert "catalogRequestId" in home.text
    assert "titleMatchesQuery" in home.text
    assert 'addEventListener("input", scheduleCatalogSearch)' in home.text
    assert "visibility: hidden" in home.text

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
        assert item["factors"]
        assert all("name" in factor and "detail" in factor for factor in item["factors"])

    cold = client.get("/recommend", params={"user_id": 9999, "k": 5}).json()
    for item in cold["items"]:
        assert item["why"].strip()
        assert "history" in item["why"].lower()


def test_similar_items_are_neighbors_excluding_seed(client: TestClient) -> None:
    response = client.get("/similar", params={"item_id": 1, "k": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["item_id"] == 1
    assert body["seed"]["item_id"] == 1
    assert len(body["items"]) == 5
    neighbor_ids = [item["item_id"] for item in body["items"]]
    assert 1 not in neighbor_ids
    assert len(set(neighbor_ids)) == 5
    for item in body["items"]:
        assert 0.0 <= float(item["match_score"]) <= 1.0
        assert item["why"].strip()
        assert "raw_score" in item

    missing = client.get("/similar", params={"item_id": 9999, "k": 3})
    assert missing.status_code == 404


def test_genre_filter_keeps_matching_titles(client: TestClient) -> None:
    genres = client.get("/genres")
    assert genres.status_code == 200
    assert "Drama" in genres.json()["genres"]

    body = client.get("/recommend", params={"user_id": 1, "k": 6, "genre": "Drama"}).json()
    assert body["genre"] == "Drama"
    assert body["items"]
    for group in ("candidates", "items", "baseline"):
        for item in body[group]:
            names = item["genres"].split("|")
            assert "Drama" in names


def test_catalog_search_stats_and_item_detail(client: TestClient) -> None:
    stats = client.get("/catalog/stats")
    assert stats.status_code == 200
    body = stats.json()
    assert body["n_items"] >= 40
    assert body["n_users"] >= 50
    assert "Drama" in body["genre_counts"]

    page = client.get("/catalog", params={"genre": "Drama", "limit": 5})
    assert page.status_code == 200
    payload = page.json()
    assert payload["total"] >= 1
    assert len(payload["items"]) <= 5
    for item in payload["items"]:
        assert "Drama" in item["genres"].split("|")

    search = client.get("/catalog", params={"q": "Night Shift"})
    assert search.status_code == 200
    titles = [item["title"] for item in search.json()["items"]]
    assert any("Night Shift" in title for title in titles)

    lantern = client.get("/catalog", params={"q": "lantern", "limit": 8})
    assert lantern.status_code == 200
    lantern_body = lantern.json()
    lantern_titles = [item["title"] for item in lantern_body["items"]]
    assert lantern_body["query"] == "lantern"
    assert lantern_body["total"] == 2
    assert lantern_titles == ["Lantern District", "Paper Lanterns"]
    assert all("lantern" in title.lower() for title in lantern_titles)
    assert "The Paper Fox" not in lantern_titles
    assert "Glass Corridor" not in lantern_titles

    detail = client.get("/items/1")
    assert detail.status_code == 200
    item = detail.json()
    assert item["item_id"] == 1
    assert item["title"]
    assert item["n_train_interactions"] >= 1

    missing = client.get("/items/9999")
    assert missing.status_code == 404


def test_year_filter_and_retrieve_width(client: TestClient) -> None:
    body = client.get("/recommend", params={"user_id": 1, "k": 6, "year_min": 2020, "year_max": 2023}).json()
    assert body["year_min"] == 2020
    assert body["year_max"] == 2023
    assert body["items"]
    for group in ("candidates", "items", "baseline"):
        for item in body[group]:
            assert 2020 <= int(item["year"]) <= 2023

    wide = client.get("/recommend", params={"user_id": 1, "k": 5, "retrieve_k": 12}).json()
    narrow = client.get("/recommend", params={"user_id": 1, "k": 5, "retrieve_k": 5}).json()
    assert wide["retrieve_k"] == 12
    assert narrow["retrieve_k"] == 5
    assert len(wide["candidates"]) == 12
    assert len(narrow["candidates"]) == 5


def test_diversify_returns_k_items_and_diversity_score(client: TestClient) -> None:
    plain = client.get("/recommend", params={"user_id": 1, "k": 8}).json()
    mixed = client.get("/recommend", params={"user_id": 1, "k": 8, "diversify": True, "mmr_lambda": 0.4}).json()
    assert mixed["diversify"] is True
    assert len(mixed["items"]) == 8
    assert 0.0 <= float(mixed["diversity"]) <= 1.0
    assert [item["item_id"] for item in plain["items"]]
    assert mixed["strategy"] == plain["strategy"]


def test_explain_endpoint_reports_pool_membership(client: TestClient) -> None:
    rec = client.get("/recommend", params={"user_id": 1, "k": 5}).json()
    item_id = rec["items"][0]["item_id"]
    explained = client.get("/explain", params={"user_id": 1, "item_id": item_id})
    assert explained.status_code == 200
    body = explained.json()
    assert body["item_id"] == item_id
    assert body["known_user"] is True
    assert body["already_seen"] is False
    assert body["why"].endswith(".")
    assert body["factors"]
    assert "tower_score" in body
    assert body["neighbors"]

    seen_id = rec["history"][0]["item_id"]
    seen = client.get("/explain", params={"user_id": 1, "item_id": seen_id}).json()
    assert seen["already_seen"] is True

    missing = client.get("/explain", params={"user_id": 1, "item_id": 9999})
    assert missing.status_code == 404

    cold = client.get("/explain", params={"user_id": 9999, "item_id": 1}).json()
    assert cold["cold_start"] is True
    assert any(factor["name"] == "cold_start" for factor in cold["factors"])


def test_feedback_hides_titles_from_later_recommendations(client: TestClient) -> None:
    first = client.get("/recommend", params={"user_id": 2, "k": 6}).json()
    target = first["items"][0]["item_id"]
    posted = client.post("/feedback", json={"user_id": 2, "item_id": target, "event": "hide"})
    assert posted.status_code == 200
    assert posted.json()["blocked"] is True

    later = client.get("/recommend", params={"user_id": 2, "k": 6}).json()
    later_ids = [item["item_id"] for item in later["items"] + later["candidates"] + later["baseline"]]
    assert target not in later_ids
    assert later["feedback"]
    assert later["feedback"][0]["item_id"] == target
    assert later["feedback"][0]["event"] == "hide"

    listed = client.get("/users/2/feedback")
    assert listed.status_code == 200
    assert listed.json()["feedback"][0]["item_id"] == target

    profile = client.get("/users/2").json()
    assert profile["feedback"][0]["event"] == "hide"

    bad = client.post("/feedback", json={"user_id": 2, "item_id": target, "event": "share"})
    assert bad.status_code == 400
    missing = client.post("/feedback", json={"user_id": 2, "item_id": 9999, "event": "like"})
    assert missing.status_code == 404


def test_batch_recommend_and_request_id_echo(client: TestClient) -> None:
    response = client.post(
        "/recommend/batch",
        json={"user_ids": [1, 3, 9999], "k": 4},
        headers={"X-Request-ID": "review-batch-1"},
    )
    assert response.status_code == 200
    assert response.headers.get("x-request-id") == "review-batch-1"
    body = response.json()
    assert body["n"] == 3
    assert [row["user_id"] for row in body["results"]] == [1, 3, 9999]
    assert body["results"][2]["cold_start"] is True
    assert len(body["results"][0]["items"]) == 4

    too_many = client.post("/recommend/batch", json={"user_ids": list(range(1, 20)), "k": 3})
    assert too_many.status_code == 422

    metrics = client.get("/metrics").json()
    assert metrics["cache"]["size"] >= 1
    assert metrics["cache"]["hits"] + metrics["cache"]["misses"] >= 1


def test_empty_genre_filter_matches_unfiltered_recommend(client: TestClient) -> None:
    plain = client.get("/recommend", params={"user_id": 1, "k": 5}).json()
    empty = client.get("/recommend", params={"user_id": 1, "k": 5, "genre": ""}).json()
    all_genres = client.get("/recommend", params={"user_id": 1, "k": 5, "genre": "all"}).json()
    plain_ids = [item["item_id"] for item in plain["items"]]
    assert [item["item_id"] for item in empty["items"]] == plain_ids
    assert [item["item_id"] for item in all_genres["items"]] == plain_ids
    assert empty["genre"] == ""
    assert all_genres["genre"] == ""

