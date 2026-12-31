from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from twolane.features import FeatureStore, genre_overlap
from twolane.popularity import PopularityBaseline


FEATURE_NAMES = ["tower_score", "popularity", "genre_overlap"]


@dataclass
class RankedItem:
    item_id: int
    score: float
    tower_score: float
    popularity: float
    genre_overlap: float


class SecondStageRanker:
    def __init__(self) -> None:
        self.model = GradientBoostingClassifier(
            n_estimators=40,
            max_depth=2,
            learning_rate=0.1,
            random_state=42,
        )
        self.fitted = False

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> SecondStageRanker:
        if len(np.unique(labels)) < 2:
            raise ValueError("ranker training needs both positive and negative candidates")
        self.model = GradientBoostingClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.08,
            random_state=42,
        )
        self.model.fit(features, labels, sample_weight=sample_weight)
        self.fitted = True
        return self

    def predict_scores(self, features: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("ranker is not fitted")
        proba = self.model.predict_proba(features)
        positive_index = list(self.model.classes_).index(1)
        return proba[:, positive_index]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "fitted": self.fitted}, path)

    @classmethod
    def load(cls, path: Path) -> SecondStageRanker:
        payload = joblib.load(path)
        ranker = cls()
        ranker.model = payload["model"]
        ranker.fitted = bool(payload["fitted"])
        return ranker


def candidate_features(
    user_id: int,
    candidates: list[tuple[int, float]],
    store: FeatureStore,
    popularity: PopularityBaseline,
) -> np.ndarray:
    user_row = store.user_index[user_id]
    user_genres = store.user_genre_matrix[user_row]
    max_pop = max(popularity.scores.values()) if popularity.scores else 1.0
    rows = []
    for item_id, tower_score in candidates:
        item_row = store.item_index[item_id]
        pop = float(popularity.scores.get(item_id, 0.0)) / max_pop
        overlap = genre_overlap(user_genres, store.item_genre_matrix[item_row])
        rows.append([float(tower_score), pop, overlap])
    if not rows:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def build_ranker_training_table(
    val: pd.DataFrame,
    train_seen: dict[int, set[int]],
    retrieve_fn,
    store: FeatureStore,
    popularity: PopularityBaseline,
    retrieve_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    feature_rows: list[np.ndarray] = []
    labels: list[int] = []
    val_items = {
        int(user_id): int(item_id)
        for user_id, item_id in zip(val["user_id"].tolist(), val["item_id"].tolist(), strict=True)
    }

    # Pointwise rows from train history: retrieved items the user already liked are positives.
    for user_id, positives in train_seen.items():
        if user_id not in store.user_index or not positives:
            continue
        candidates = retrieve_fn(user_id, set(), retrieve_k)
        features = candidate_features(user_id, candidates, store, popularity)
        for row, (item_id, _) in zip(features, candidates, strict=True):
            feature_rows.append(row)
            labels.append(1 if item_id in positives else 0)

    for user_id, target in val_items.items():
        if user_id not in store.user_index:
            continue
        seen = set(train_seen.get(user_id, set()))
        candidates = retrieve_fn(user_id, seen, retrieve_k)
        candidate_ids = {item_id for item_id, _ in candidates}
        if target not in candidate_ids and target in store.item_index and target not in seen:
            candidates = list(candidates) + [(target, 0.0)]
        features = candidate_features(user_id, candidates, store, popularity)
        for row, (item_id, _) in zip(features, candidates, strict=True):
            feature_rows.append(row)
            labels.append(1 if item_id == target else 0)
    if not feature_rows:
        raise ValueError("no ranker training rows were built")
    return np.vstack(feature_rows), np.asarray(labels, dtype=np.int64)


def rank_candidates(
    ranker: SecondStageRanker,
    user_id: int,
    candidates: list[tuple[int, float]],
    store: FeatureStore,
    popularity: PopularityBaseline,
    k: int,
) -> list[RankedItem]:
    if not candidates:
        return []
    features = candidate_features(user_id, candidates, store, popularity)
    scores = ranker.predict_scores(features)
    ranked: list[RankedItem] = []
    for (item_id, tower_score), score, row in zip(candidates, scores, features, strict=True):
        ranked.append(
            RankedItem(
                item_id=int(item_id),
                score=float(score),
                tower_score=float(tower_score),
                popularity=float(row[1]),
                genre_overlap=float(row[2]),
            )
        )
    ranked.sort(key=lambda item: (-item.score, -item.tower_score, item.item_id))
    return ranked[:k]
