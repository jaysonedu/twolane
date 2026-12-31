from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def split_genres(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part for part in text.split("|") if part]


@dataclass
class FeatureStore:
    user_ids: list[int]
    item_ids: list[int]
    user_index: dict[int, int]
    item_index: dict[int, int]
    genres: list[str]
    user_genre_matrix: np.ndarray
    item_genre_matrix: np.ndarray

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def n_genres(self) -> int:
        return len(self.genres)


def build_feature_store(users: pd.DataFrame, items: pd.DataFrame) -> FeatureStore:
    user_ids = sorted(int(uid) for uid in users["user_id"].tolist())
    item_ids = sorted(int(iid) for iid in items["item_id"].tolist())
    user_index = {uid: idx for idx, uid in enumerate(user_ids)}
    item_index = {iid: idx for idx, iid in enumerate(item_ids)}

    genre_set: set[str] = set()
    for value in list(users["preferred_genres"]) + list(items["genres"]):
        genre_set.update(split_genres(value))
    genres = sorted(genre_set)
    genre_index = {name: idx for idx, name in enumerate(genres)}

    user_genre_matrix = np.zeros((len(user_ids), len(genres)), dtype=np.float32)
    item_genre_matrix = np.zeros((len(item_ids), len(genres)), dtype=np.float32)

    users_by_id = users.set_index("user_id")
    items_by_id = items.set_index("item_id")
    for uid in user_ids:
        for genre in split_genres(users_by_id.loc[uid, "preferred_genres"]):
            user_genre_matrix[user_index[uid], genre_index[genre]] = 1.0
    for iid in item_ids:
        for genre in split_genres(items_by_id.loc[iid, "genres"]):
            item_genre_matrix[item_index[iid], genre_index[genre]] = 1.0

    return FeatureStore(
        user_ids=user_ids,
        item_ids=item_ids,
        user_index=user_index,
        item_index=item_index,
        genres=genres,
        user_genre_matrix=user_genre_matrix,
        item_genre_matrix=item_genre_matrix,
    )


def genre_overlap(user_genres: np.ndarray, item_genres: np.ndarray) -> float:
    denom = float(user_genres.sum() + item_genres.sum())
    if denom == 0:
        return 0.0
    return float(2.0 * np.minimum(user_genres, item_genres).sum() / denom)
