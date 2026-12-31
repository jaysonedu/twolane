from twolane.metrics import coverage_at_k, evaluate_ranking, ndcg_at_k, recall_at_k


def test_recall_and_ndcg_for_hit_and_miss() -> None:
    assert recall_at_k([4, 2, 9], [2], k=3) == 1.0
    assert recall_at_k([4, 8, 9], [2], k=3) == 0.0
    assert ndcg_at_k([2, 4, 9], [2], k=3) == 1.0
    second = ndcg_at_k([4, 2, 9], [2], k=3)
    assert 0.6 < second < 0.7


def test_coverage_counts_unique_catalog_items() -> None:
    recs = {1: [1, 2, 3], 2: [2, 3, 4]}
    assert coverage_at_k(recs, catalog_size=10, k=3) == 0.4


def test_evaluate_ranking_averages_users() -> None:
    recs = {1: [7, 1, 2], 2: [3, 4, 5]}
    relevant = {1: [7], 2: [9]}
    metrics = evaluate_ranking(recs, relevant, catalog_size=10, k=3)
    assert metrics["recall@3"] == 0.5
    assert metrics["ndcg@3"] == 0.5
    assert metrics["n_users"] == 2.0
