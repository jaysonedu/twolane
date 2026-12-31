from twolane.data import load_sample
from twolane.popularity import PopularityBaseline
from twolane.split import leave_one_out_by_time, seen_items


def test_sample_dataset_loads_offline() -> None:
    dataset = load_sample()
    assert dataset.n_users >= 50
    assert dataset.n_items >= 40
    assert len(dataset.interactions) >= 500
    assert {"user_id", "item_id", "rating", "click", "timestamp"} <= set(dataset.interactions.columns)


def test_popularity_excludes_seen_items() -> None:
    dataset = load_sample()
    split = leave_one_out_by_time(dataset.interactions)
    model = PopularityBaseline().fit(split.train)
    seen = seen_items(split.train)
    user_id = int(split.test["user_id"].iloc[0])
    recs = model.recommend_ids(seen[user_id], k=10)
    assert len(recs) == 10
    assert set(recs).isdisjoint(seen[user_id])
    assert recs == sorted(recs, key=lambda item: (-model.scores[item], item))
