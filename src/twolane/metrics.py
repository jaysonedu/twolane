from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def recall_at_k(recommended: Sequence[int], relevant: Iterable[int], k: int) -> float:
    relevant_set = set(int(item) for item in relevant)
    if not relevant_set:
        return 0.0
    hits = len(set(recommended[:k]) & relevant_set)
    return hits / len(relevant_set)


def ndcg_at_k(recommended: Sequence[int], relevant: Iterable[int], k: int) -> float:
    relevant_set = set(int(item) for item in relevant)
    if not relevant_set:
        return 0.0
    dcg = 0.0
    for rank, item_id in enumerate(recommended[:k], start=1):
        if int(item_id) in relevant_set:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def coverage_at_k(recommendations: Mapping[int, Sequence[int]], catalog_size: int, k: int) -> float:
    if catalog_size <= 0:
        return 0.0
    shown: set[int] = set()
    for items in recommendations.values():
        shown.update(int(item) for item in items[:k])
    return len(shown) / catalog_size


def evaluate_ranking(
    recommendations: Mapping[int, Sequence[int]],
    relevant: Mapping[int, Iterable[int]],
    catalog_size: int,
    k: int = 10,
) -> dict[str, float]:
    recalls: list[float] = []
    ndcgs: list[float] = []
    for user_id, recs in recommendations.items():
        truth = relevant.get(int(user_id), [])
        recalls.append(recall_at_k(recs, truth, k))
        ndcgs.append(ndcg_at_k(recs, truth, k))
    n = max(len(recalls), 1)
    return {
        f"recall@{k}": sum(recalls) / n,
        f"ndcg@{k}": sum(ndcgs) / n,
        f"coverage@{k}": coverage_at_k(recommendations, catalog_size, k),
        "n_users": float(len(recommendations)),
    }
