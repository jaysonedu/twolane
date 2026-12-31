from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from twolane.features import split_genres


def mmr_rerank(
    item_ids: Sequence[int],
    relevance: Sequence[float],
    similarity: Callable[[int, int], float],
    k: int,
    lambda_: float = 0.7,
) -> list[int]:
    """Maximal marginal relevance: mix ranker relevance with novelty versus already chosen titles."""
    if k <= 0 or not item_ids:
        return []
    mix = min(1.0, max(0.0, float(lambda_)))
    remaining = list(zip((int(item_id) for item_id in item_ids), (float(score) for score in relevance), strict=True))
    selected: list[int] = []
    target = min(int(k), len(remaining))
    while remaining and len(selected) < target:
        best_index = 0
        best_score = float("-inf")
        for index, (item_id, rel) in enumerate(remaining):
            if not selected:
                score = rel
            else:
                nearest = max(similarity(item_id, other) for other in selected)
                score = mix * rel - (1.0 - mix) * nearest
            if score > best_score or (score == best_score and item_id < remaining[best_index][0]):
                best_score = score
                best_index = index
        chosen_id, _ = remaining.pop(best_index)
        selected.append(chosen_id)
    return selected


def genre_jaccard(left: str | list[str], right: str | list[str]) -> float:
    a = set(left if isinstance(left, list) else split_genres(left))
    b = set(right if isinstance(right, list) else split_genres(right))
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def intra_list_diversity(genre_lists: Sequence[str | list[str]]) -> float:
    if len(genre_lists) < 2:
        return 1.0 if genre_lists else 0.0
    distances: list[float] = []
    for i, left in enumerate(genre_lists):
        for right in genre_lists[i + 1 :]:
            distances.append(1.0 - genre_jaccard(left, right))
    return float(np.mean(distances)) if distances else 0.0
