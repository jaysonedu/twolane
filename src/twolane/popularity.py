from __future__ import annotations

from collections import Counter

import pandas as pd


class PopularityBaseline:
    """Rank unseen items by train-set interaction count, then mean rating."""

    def __init__(self) -> None:
        self.ranked_items: list[int] = []
        self.scores: dict[int, float] = {}

    def fit(self, train: pd.DataFrame) -> PopularityBaseline:
        counts = Counter(int(item) for item in train["item_id"].tolist())
        mean_rating = train.groupby("item_id")["rating"].mean().to_dict() if "rating" in train.columns else {}
        scored = []
        for item_id, count in counts.items():
            rating = float(mean_rating.get(item_id, 0.0))
            score = float(count) + 0.01 * rating
            scored.append((score, item_id))
            self.scores[item_id] = score
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        self.ranked_items = [item_id for _, item_id in scored]
        return self

    def recommend(self, user_id: int, seen: set[int], k: int = 10) -> list[tuple[int, float]]:
        del user_id
        results: list[tuple[int, float]] = []
        for item_id in self.ranked_items:
            if item_id in seen:
                continue
            results.append((item_id, self.scores[item_id]))
            if len(results) >= k:
                break
        return results

    def recommend_ids(self, seen: set[int], k: int = 10) -> list[int]:
        return [item_id for item_id, _ in self.recommend(0, seen, k)]
