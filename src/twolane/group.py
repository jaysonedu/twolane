"""Aggregate several users' scores into one shared list."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from twolane.diversity import scale_relevance

AGGREGATIONS = ("average", "least_misery", "most_pleasure", "fair")
MIN_GROUP, MAX_GROUP = 2, 8


def normalize_aggregation(value: str | None) -> str:
    name = (value or "average").strip().lower()
    if name not in AGGREGATIONS:
        raise ValueError(f"unknown aggregation {value!r}; expected one of {', '.join(AGGREGATIONS)}")
    return name


def validate_group(user_ids: Sequence[int]) -> list[int]:
    members = list(dict.fromkeys(int(u) for u in user_ids))
    if not MIN_GROUP <= len(members) <= MAX_GROUP:
        raise ValueError(f"a group needs {MIN_GROUP} to {MAX_GROUP} distinct users")
    return members


def normalize_member_scores(scores: Mapping[int, float]) -> dict[int, float]:
    """Scale one member's scores to [0, 1] so members are comparable."""
    ids = list(scores)
    return dict(zip(ids, scale_relevance([scores[i] for i in ids]), strict=True))


def aggregate(values: Sequence[float], method: str) -> float:
    if method == "least_misery":
        return min(values)
    if method == "most_pleasure":
        return max(values)
    return sum(values) / len(values)


def group_rank(
    member_scores: Mapping[int, Mapping[int, float]],
    k: int,
    method: str = "average",
) -> list[tuple[int, float]]:
    """Rank titles every member has a score for.

    ``fair`` gives each slot to the member with the lowest running satisfaction,
    who picks their best remaining title.
    """
    method = normalize_aggregation(method)
    members = list(member_scores)
    if not members:
        return []
    shared = set.intersection(*(set(member_scores[m]) for m in members))

    def values(item_id: int) -> list[float]:
        return [member_scores[m][item_id] for m in members]

    def key(item_id: int):
        vals = values(item_id)
        return (-aggregate(vals, method), -sum(vals) / len(vals), item_id)

    ordered = sorted(shared, key=key)
    if method != "fair":
        return [(i, aggregate(values(i), method)) for i in ordered[:k]]

    totals = {m: 0.0 for m in members}
    remaining = list(ordered)
    chosen: list[tuple[int, float]] = []
    while remaining and len(chosen) < k:
        picker = min(members, key=lambda m: (totals[m], members.index(m)))
        pick = min(remaining, key=lambda i: (-member_scores[picker][i], key(i)))
        remaining.remove(pick)
        for m in members:
            totals[m] += member_scores[m][pick]
        chosen.append((pick, aggregate(values(pick), method)))
    return chosen
