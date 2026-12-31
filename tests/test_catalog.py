import pandas as pd
import pytest

from twolane.catalog import catalog_stats, item_record, search_catalog
from twolane.data import load_sample, _validate


def test_sample_catalog_has_no_orphans_or_duplicates() -> None:
    dataset = load_sample()
    assert not dataset.users["user_id"].duplicated().any()
    assert not dataset.items["item_id"].duplicated().any()
    assert set(dataset.interactions["user_id"]).issubset(set(dataset.users["user_id"]))
    assert set(dataset.interactions["item_id"]).issubset(set(dataset.items["item_id"]))


def test_validate_rejects_duplicate_items_and_orphan_interactions() -> None:
    dataset = load_sample()
    items = pd.concat([dataset.items, dataset.items.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate item_id"):
        _validate(dataset.users, items, dataset.interactions)

    interactions = dataset.interactions.copy()
    interactions.loc[0, "item_id"] = 9999
    with pytest.raises(ValueError, match="unknown item_id"):
        _validate(dataset.users, dataset.items, interactions)


def test_search_catalog_filters_title_genre_and_year() -> None:
    items = load_sample().items
    page = search_catalog(items, query="lantern", limit=10)
    titles = [row["title"] for row in page["items"]]
    assert page["total"] == 2
    assert titles == ["Lantern District", "Paper Lanterns"]
    assert all("lantern" in title.lower() for title in titles)
    assert "The Paper Fox" not in titles

    paper = search_catalog(items, query="paper", limit=10)
    paper_titles = [row["title"] for row in paper["items"]]
    assert paper["total"] == 2
    assert paper_titles == ["Paper Lanterns", "The Paper Fox"]
    assert all("paper" in title.lower() for title in paper_titles)

    drama = search_catalog(items, genre="Drama", year_min=2018, year_max=2020, limit=50)
    assert drama["total"] >= 1
    for row in drama["items"]:
        assert "Drama" in row["genres"].split("|")
        assert 2018 <= row["year"] <= 2020

    empty = search_catalog(items, query="zzzz-no-such-title")
    assert empty["total"] == 0
    assert empty["items"] == []


def test_catalog_stats_and_item_record() -> None:
    dataset = load_sample()
    stats = catalog_stats(dataset.users, dataset.items, dataset.interactions)
    assert stats["n_users"] == dataset.n_users
    assert stats["n_items"] == dataset.n_items
    assert 0.0 < stats["sparsity"] < 1.0
    assert stats["year_min"] <= stats["year_max"]
    assert stats["genre_counts"]["Drama"] >= 1

    record = item_record(dataset.items, 1, train=dataset.interactions)
    assert record["item_id"] == 1
    assert record["title"]
    assert record["n_train_interactions"] >= 1
    with pytest.raises(KeyError):
        item_record(dataset.items, 9999)
