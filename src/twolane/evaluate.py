from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from twolane.metrics import evaluate_ranking
from twolane.paths import ARTIFACTS_DIR, PROCESSED_DIR
from twolane.popularity import PopularityBaseline
from twolane.split import seen_items


def load_processed(processed_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    root = processed_dir or PROCESSED_DIR
    required = ["users.csv", "items.csv", "train.csv", "val.csv", "test.csv"]
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"processed data missing {missing} in {root}. Run python -m twolane prepare first."
        )
    return {name.removesuffix(".csv"): pd.read_csv(root / name) for name in required}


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
