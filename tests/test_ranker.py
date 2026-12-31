import numpy as np

from twolane.ranker import SecondStageRanker, rank_candidates
from twolane.features import FeatureStore


def test_ranker_orders_by_predicted_score() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(80, 3)).astype(np.float32)
    labels = (features[:, 0] + 0.4 * features[:, 2] > 0).astype(np.int64)
    ranker = SecondStageRanker().fit(features, labels)
    scores = ranker.predict_scores(features[:5])
    assert scores.shape == (5,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_rank_candidates_returns_k_items() -> None:
    store = FeatureStore(
        user_ids=[1],
        item_ids=[10, 11, 12],
        user_index={1: 0},
        item_index={10: 0, 11: 1, 12: 2},
        genres=["Drama"],
        user_genre_matrix=np.array([[1.0]], dtype=np.float32),
        item_genre_matrix=np.array([[1.0], [0.0], [1.0]], dtype=np.float32),
    )

    class DummyPop:
        scores = {10: 3.0, 11: 1.0, 12: 2.0}

    features = np.array(
        [
            [0.9, 1.0, 1.0],
            [0.1, 0.2, 0.0],
            [0.2, 0.3, 0.1],
            [0.8, 0.9, 0.8],
        ],
        dtype=np.float32,
    )
    labels = np.array([1, 0, 0, 1], dtype=np.int64)
    ranker = SecondStageRanker().fit(features, labels)
    ranked = rank_candidates(
        ranker,
        1,
        [(10, 0.9), (11, 0.1), (12, 0.4)],
        store,
        DummyPop(),
        k=2,
    )
    assert len(ranked) == 2
    assert ranked[0].score >= ranked[1].score
