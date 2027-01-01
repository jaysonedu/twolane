"""Coverage, diversity, and popularity-bias metrics across users."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from twolane.config import SETTINGS
from twolane.diversity import intra_list_diversity, make_similarity, rerank_by_strength
from twolane.evaluate import relevant_from_holdout
from twolane.metrics import coverage_at_k, evaluate_ranking
from twolane.popularity import PopularityBaseline
from twolane.ranker import rank_candidates
from twolane.retrieve import retrieve_candidates
from twolane.split import seen_items

HEAD_SHARE = 0.2
SWEEP = (0.0, 0.25, 0.5, 0.75)


def gini_at_k(recommendations: Mapping[int, Sequence[int]], catalog: Sequence[int], k: int) -> float:
    """Inequality of exposure over the whole catalog. 0 is even, 1 is fully concentrated."""
    counts = Counter(int(i) for recs in recommendations.values() for i in recs[:k])
    values = np.sort(np.asarray([counts.get(int(i), 0) for i in catalog], dtype=np.float64))
    total = values.sum()
    if not total:
        return 0.0
    n = len(values)
    ranks = np.arange(1, n + 1)
    return float((2 * (ranks * values).sum()) / (n * total) - (n + 1) / n)


def diversity_at_k(recommendations: Mapping[int, Sequence[int]], genres: Mapping[int, str], k: int) -> float:
    scores = [intra_list_diversity([genres.get(int(i), "") for i in recs[:k]]) for recs in recommendations.values()]
    return float(np.mean(scores)) if scores else 0.0


def head_items(catalog: Sequence[int], counts: Mapping[int, int], share: float = HEAD_SHARE) -> set[int]:
    ordered = sorted((int(i) for i in catalog), key=lambda i: (-counts.get(i, 0), i))
    return set(ordered[: math.ceil(share * len(ordered))])


def beyond_accuracy(
    recommendations: Mapping[int, Sequence[int]],
    genres: Mapping[int, str],
    counts: Mapping[int, int],
    history: Mapping[int, set[int]],
    k: int = 10,
) -> dict[str, float]:
    catalog = sorted(genres)
    head = head_items(catalog, counts)
    tail = [i for i in catalog if i not in head]
    shown = [int(i) for recs in recommendations.values() for i in recs[:k]]
    distinct = set(shown)

    def mean_pop(ids) -> float:
        ids = list(ids)
        return float(np.mean([counts.get(i, 0) for i in ids])) if ids else 0.0

    lifts = []
    for user_id, recs in recommendations.items():
        base = mean_pop(history.get(user_id, set()))
        if base > 0 and recs[:k]:
            lifts.append((mean_pop(recs[:k]) - base) / base)
    return {
        "coverage": coverage_at_k(recommendations, len(catalog), k),
        "tail_coverage": len(distinct - head) / len(tail) if tail else 0.0,
        "gini": gini_at_k(recommendations, catalog, k),
        "diversity": diversity_at_k(recommendations, genres, k),
        "avg_popularity": mean_pop(shown),
        "head_share": sum(i in head for i in shown) / len(shown) if shown else 0.0,
        "popularity_lift": float(np.mean(lifts)) if lifts else 0.0,
    }


def evaluate_beyond_accuracy(tables, model, store, index, ranker, k: int = 10, max_users: int = 200) -> dict[str, Any]:
    train, test, items = tables["train"], tables["test"], tables["items"]
    genres = {int(i): str(g) for i, g in zip(items["item_id"], items["genres"], strict=True)}
    counts = Counter(int(i) for i in train["item_id"].tolist())
    seen = seen_items(train)
    relevant = relevant_from_holdout(test)
    popularity = PopularityBaseline().fit(train)
    users = sorted(u for u in relevant if u in store.user_index)[:max_users]
    sim = make_similarity("genre", genres, lambda a, b: None)

    lists: dict[str, dict[int, list[int]]] = {"popularity": {}, "two-tower": {}}
    if ranker is not None:
        lists["two-tower+ranker"] = {}
    sweep: dict[float, dict[int, list[int]]] = {s: {} for s in SWEEP}
    for user_id in users:
        blocked = seen.get(user_id, set())
        lists["popularity"][user_id] = popularity.recommend_ids(blocked, k=k)
        hits = retrieve_candidates(model, store, index, user_id, blocked, k=max(k, SETTINGS.retrieve_k))
        lists["two-tower"][user_id] = [i for i, _ in hits[:k]]
        pool = hits
        if ranker is not None:
            pool = [(r.item_id, r.score) for r in rank_candidates(ranker, user_id, hits, store, popularity, k=len(hits))]
            lists["two-tower+ranker"][user_id] = [i for i, _ in pool[:k]]
        for strength in SWEEP:
            sweep[strength][user_id] = rerank_by_strength(pool, sim, k, strength)

    def row(recs) -> dict[str, float]:
        accuracy = evaluate_ranking(recs, relevant, len(genres), k=k)
        return {
            "recall": accuracy[f"recall@{k}"],
            "ndcg": accuracy[f"ndcg@{k}"],
            **beyond_accuracy(recs, genres, counts, seen, k),
        }

    head = head_items(genres, counts)
    total = sum(counts.values())
    return {
        "k": k,
        "n_users": len(users),
        "n_items": len(genres),
        "n_head_items": len(head),
        "train_head_share": sum(counts[i] for i in head) / total if total else 0.0,
        "models": [{"model": name, **row(recs)} for name, recs in lists.items()],
        "diversity_sweep": [{"strength": s, **row(recs)} for s, recs in sweep.items()],
    }
