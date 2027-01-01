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


SIMILARITY_MODES = ("embedding", "genre", "blend")
SWEEP_STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


def normalize_similarity(value: str | None) -> str:
    name = (value or "embedding").strip().lower()
    if name not in SIMILARITY_MODES:
        raise ValueError(f"unknown similarity {value!r}; expected one of {', '.join(SIMILARITY_MODES)}")
    return name


def lambda_for_strength(strength: float) -> float:
    """Map a diversity strength (0 keeps relevance order, 1 favors novelty) to an MMR lambda."""
    return 1.0 - min(1.0, max(0.0, float(strength)))


def scale_relevance(scores: Sequence[float]) -> list[float]:
    """Min-max scale scores to [0, 1] so relevance and similarity share a range."""
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if high - low < 1e-12:
        return [1.0 for _ in scores]
    return [(float(score) - low) / (high - low) for score in scores]


def make_similarity(
    mode: str,
    genres: dict[int, str],
    cosine: Callable[[int, int], float | None],
) -> Callable[[int, int], float]:
    parsed = {item_id: split_genres(value) for item_id, value in genres.items()}

    def by_genre(left: int, right: int) -> float:
        return genre_jaccard(parsed.get(left, []), parsed.get(right, []))

    def by_embedding(left: int, right: int) -> float:
        value = cosine(left, right)
        return by_genre(left, right) if value is None else value

    def by_blend(left: int, right: int) -> float:
        return 0.5 * by_genre(left, right) + 0.5 * max(0.0, by_embedding(left, right))

    return {"embedding": by_embedding, "genre": by_genre, "blend": by_blend}[normalize_similarity(mode)]


def rerank_by_strength(
    scored: Sequence[tuple[int, float]],
    similarity: Callable[[int, int], float],
    k: int,
    strength: float,
) -> list[int]:
    """Rerank a relevance-ordered pool. Zero strength returns the pool's own top k."""
    if strength <= 0:
        return [int(item_id) for item_id, _ in scored[:k]]
    return mmr_rerank(
        [item_id for item_id, _ in scored],
        scale_relevance([score for _, score in scored]),
        similarity,
        k=k,
        lambda_=lambda_for_strength(strength),
    )


def tradeoff_report(
    scored: Sequence[tuple[int, float]],
    chosen: Sequence[int],
    genres: dict[int, str],
    k: int,
) -> dict[str, float | int]:
    """Compare a reranked list with the plain top k of the same pool."""
    plain = [int(item_id) for item_id, _ in scored[:k]]
    scaled = dict(zip((int(i) for i, _ in scored), scale_relevance([s for _, s in scored]), strict=True))

    def diversity(ids: Sequence[int]) -> float:
        return intra_list_diversity([genres.get(i, "") for i in ids])

    def relevance(ids: Sequence[int]) -> float:
        return float(np.mean([scaled[i] for i in ids])) if ids else 0.0

    def n_genres(ids: Sequence[int]) -> int:
        return len({name for i in ids for name in split_genres(genres.get(i, ""))})

    before, after = diversity(plain), diversity(chosen)
    return {
        "diversity_before": before,
        "diversity_after": after,
        "diversity_gain": after - before,
        "relevance_before": relevance(plain),
        "relevance_after": relevance(chosen),
        "genres_before": n_genres(plain),
        "genres_after": n_genres(chosen),
        "n_replaced": len(set(chosen) - set(plain)),
    }
