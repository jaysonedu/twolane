from __future__ import annotations

from pathlib import Path

import numpy as np

from twolane.config import SETTINGS
from twolane.paths import ARTIFACTS_DIR
from twolane.popularity import PopularityBaseline
from twolane.prepare import load_processed
from twolane.ranker import SecondStageRanker, build_ranker_training_table
from twolane.retrieve import retrieve_candidates
from twolane.split import seen_items
from twolane.train import load_trained, train_two_tower


def train_ranker(artifacts_dir: Path | None = None) -> dict[str, int | float | str]:
    root = artifacts_dir or ARTIFACTS_DIR
    tables = load_processed()
    model, store, index = load_trained(root)
    popularity = PopularityBaseline().fit(tables["train"])
    seen = seen_items(tables["train"])

    def retrieve_fn(user_id: int, user_seen: set[int], k: int) -> list[tuple[int, float]]:
        return retrieve_candidates(model, store, index, user_id, user_seen, k)

    features, labels = build_ranker_training_table(
        tables["val"],
        seen,
        retrieve_fn,
        store,
        popularity,
        retrieve_k=SETTINGS.retrieve_k,
    )
    positives = max(int(labels.sum()), 1)
    negatives = max(int(len(labels) - positives), 1)
    sample_weight = np.where(labels == 1, negatives / positives, 1.0)
    ranker = SecondStageRanker().fit(features, labels, sample_weight=sample_weight)
    ranker.save(root / "ranker.joblib")
    return {
        "model": "ranker",
        "n_rows": int(len(labels)),
        "n_positives": int(labels.sum()),
        "retrieve_k": SETTINGS.retrieve_k,
    }


def train_all(source: str = "sample", artifacts_dir: Path | None = None, epochs: int | None = None) -> dict:
    tower_summary = train_two_tower(source=source, artifacts_dir=artifacts_dir, epochs=epochs)
    ranker_summary = train_ranker(artifacts_dir=artifacts_dir)
    return {"two_tower": tower_summary, "ranker": ranker_summary}
