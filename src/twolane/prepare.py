from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from twolane.catalog import catalog_stats
from twolane.data import load_dataset
from twolane.paths import PROCESSED_DIR
from twolane.split import leave_one_out_by_time


def prepare(source: str = "sample", output_dir: Path | None = None) -> dict[str, int | str]:
    dataset = load_dataset(source)
    split = leave_one_out_by_time(dataset.interactions)
    out = output_dir or PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)

    dataset.users.to_csv(out / "users.csv", index=False)
    dataset.items.to_csv(out / "items.csv", index=False)
    split.train.to_csv(out / "train.csv", index=False)
    split.val.to_csv(out / "val.csv", index=False)
    split.test.to_csv(out / "test.csv", index=False)

    stats = catalog_stats(dataset.users, dataset.items, dataset.interactions)
    summary = {
        "source": dataset.source,
        "strategy": split.strategy,
        "n_users": dataset.n_users,
        "n_items": dataset.n_items,
        "n_interactions": int(len(dataset.interactions)),
        "n_train": int(len(split.train)),
        "n_val": int(len(split.val)),
        "n_test": int(len(split.test)),
        "sparsity": stats["sparsity"],
        "year_min": stats["year_min"],
        "year_max": stats["year_max"],
        "n_genres": stats["n_genres"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "catalog_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return summary


def load_processed(processed_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    root = processed_dir or PROCESSED_DIR
    required = ["users.csv", "items.csv", "train.csv", "val.csv", "test.csv"]
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"processed data missing {missing} in {root}. Run python -m twolane prepare first."
        )
    return {name.removesuffix(".csv"): pd.read_csv(root / name) for name in required}
