"""Counterfactual history edits applied as deltas to a user's representation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MAX_EDITS = 10


def shift_genres(
    genres: np.ndarray,
    added: Sequence[np.ndarray],
    removed: Sequence[np.ndarray],
    influence: float = 0.5,
) -> np.ndarray:
    """Adjust genre weights by the net count of edited titles per genre.

    The square root lets repeated edits count more with diminishing returns.
    """
    delta = np.zeros(len(genres), dtype=np.float32)
    for vector in added:
        delta += vector
    for vector in removed:
        delta -= vector
    step = influence * np.sign(delta) * np.sqrt(np.abs(delta))
    return np.clip(genres + step, 0.0, 1.0).astype(np.float32)


def shift_query(query: np.ndarray, encoded_before: np.ndarray, encoded_after: np.ndarray) -> np.ndarray:
    """Apply the tower's change to the served query, keeping any taste blending."""
    delta = encoded_after - encoded_before
    if not np.any(delta):
        return query
    shifted = query + delta
    norm = float(np.linalg.norm(shifted))
    return (shifted / norm).astype(np.float32) if norm > 1e-8 else query


def compare_lists(before: Sequence[int], after: Sequence[int]) -> dict:
    old = {item_id: pos for pos, item_id in enumerate(before, start=1)}
    new = {item_id: pos for pos, item_id in enumerate(after, start=1)}
    kept = [i for i in after if i in old]
    return {
        "entered": [i for i in after if i not in old],
        "dropped": [i for i in before if i not in new],
        "moves": {i: old[i] - new[i] for i in kept},
        "overlap": len(kept) / len(before) if before else (1.0 if not after else 0.0),
    }
