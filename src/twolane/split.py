from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from twolane.config import SETTINGS


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    strategy: str = "leave-one-out-by-time"


def leave_one_out_by_time(
    interactions: pd.DataFrame,
    min_user_interactions: int = SETTINGS.min_user_interactions,
) -> Split:
    """Hold out each user's last interaction for test and the previous one for val.

    Users with fewer than ``min_user_interactions`` stay entirely in train so
    evaluation users always have history.
    """
    required = {"user_id", "item_id", "timestamp"}
    if not required.issubset(interactions.columns):
        raise ValueError(f"interactions missing columns: {required - set(interactions.columns)}")

    ordered = interactions.sort_values(["user_id", "timestamp", "item_id"]).reset_index(drop=True)
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in ordered.groupby("user_id", sort=True):
        group = group.reset_index(drop=True)
        if len(group) < min_user_interactions:
            train_parts.append(group)
            continue
        train_parts.append(group.iloc[:-2])
        val_parts.append(group.iloc[[-2]])
        test_parts.append(group.iloc[[-1]])

    train = pd.concat(train_parts, ignore_index=True) if train_parts else ordered.iloc[0:0]
    val = pd.concat(val_parts, ignore_index=True) if val_parts else ordered.iloc[0:0]
    test = pd.concat(test_parts, ignore_index=True) if test_parts else ordered.iloc[0:0]
    return Split(train=train, val=val, test=test)


def seen_items(frame: pd.DataFrame) -> dict[int, set[int]]:
    seen: dict[int, set[int]] = {}
    for user_id, item_id in zip(frame["user_id"].tolist(), frame["item_id"].tolist(), strict=True):
        seen.setdefault(int(user_id), set()).add(int(item_id))
    return seen
