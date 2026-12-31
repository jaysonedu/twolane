from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from twolane.config import SETTINGS
from twolane.metrics import evaluate_ranking
from twolane.paths import ARTIFACTS_DIR
from twolane.popularity import PopularityBaseline
from twolane.prepare import load_processed
from twolane.ranker import SecondStageRanker, rank_candidates
from twolane.retrieve import retrieve_candidates
from twolane.split import seen_items
from twolane.train import load_trained


def relevant_from_holdout(holdout: pd.DataFrame) -> dict[int, list[int]]:
    relevant: dict[int, list[int]] = {}
    for user_id, item_id in zip(holdout["user_id"].tolist(), holdout["item_id"].tolist(), strict=True):
        relevant.setdefault(int(user_id), []).append(int(item_id))
    return relevant


def evaluate_popularity(
    processed_dir: Path | None = None,
    k: int = 10,
    output_path: Path | None = None,
) -> dict[str, float | str]:
    tables = load_processed(processed_dir)
    train, test, items = tables["train"], tables["test"], tables["items"]
    model = PopularityBaseline().fit(train)
    seen = seen_items(train)
    recommendations: dict[int, list[int]] = {}
    for user_id in sorted(int(uid) for uid in test["user_id"].unique()):
        recommendations[user_id] = model.recommend_ids(seen.get(user_id, set()), k=k)

    metrics = evaluate_ranking(
        recommendations,
        relevant_from_holdout(test),
        catalog_size=int(items["item_id"].nunique()),
        k=k,
    )
    payload: dict[str, float | str] = {"model": "popularity", **metrics}
    path = output_path or (ARTIFACTS_DIR / "metrics_popularity.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def evaluate_two_tower(
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    k: int = 10,
    output_path: Path | None = None,
) -> dict[str, float | str]:
    tables = load_processed(processed_dir)
    train, test, items = tables["train"], tables["test"], tables["items"]
    model, store, index = load_trained(artifacts_dir)
    seen = seen_items(train)
    recommendations: dict[int, list[int]] = {}
    for user_id in sorted(int(uid) for uid in test["user_id"].unique()):
        hits = retrieve_candidates(
            model,
            store,
            index,
            user_id,
            seen.get(user_id, set()),
            k=max(k, SETTINGS.retrieve_k),
        )
        recommendations[user_id] = [item_id for item_id, _ in hits[:k]]

    metrics = evaluate_ranking(
        recommendations,
        relevant_from_holdout(test),
        catalog_size=int(items["item_id"].nunique()),
        k=k,
    )
    payload: dict[str, float | str] = {"model": "two-tower", **metrics}
    path = output_path or (ARTIFACTS_DIR / "metrics_two_tower.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def evaluate_ranked(
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    k: int = 10,
    output_path: Path | None = None,
) -> dict[str, float | str]:
    tables = load_processed(processed_dir)
    train, test, items = tables["train"], tables["test"], tables["items"]
    root = artifacts_dir or ARTIFACTS_DIR
    model, store, index = load_trained(root)
    ranker = SecondStageRanker.load(root / "ranker.joblib")
    popularity = PopularityBaseline().fit(train)
    seen = seen_items(train)
    recommendations: dict[int, list[int]] = {}
    for user_id in sorted(int(uid) for uid in test["user_id"].unique()):
        candidates = retrieve_candidates(
            model,
            store,
            index,
            user_id,
            seen.get(user_id, set()),
            k=SETTINGS.retrieve_k,
        )
        ranked = rank_candidates(ranker, user_id, candidates, store, popularity, k=k)
        recommendations[user_id] = [item.item_id for item in ranked]

    metrics = evaluate_ranking(
        recommendations,
        relevant_from_holdout(test),
        catalog_size=int(items["item_id"].nunique()),
        k=k,
    )
    payload: dict[str, float | str] = {"model": "two-tower+ranker", **metrics}
    path = output_path or (ARTIFACTS_DIR / "metrics_ranked.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
