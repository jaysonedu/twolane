from __future__ import annotations

import numpy as np
import torch

from twolane.features import FeatureStore
from twolane.index import EmbeddingIndex
from twolane.model import TwoTowerModel


def encode_user(
    model: TwoTowerModel,
    store: FeatureStore,
    user_id: int,
    genre_vector: np.ndarray | None = None,
) -> np.ndarray:
    if user_id not in store.user_index:
        raise KeyError(f"unknown user_id {user_id}")
    row = store.user_index[user_id]
    user_ids = torch.tensor([row], dtype=torch.long)
    genres = store.user_genre_matrix[row : row + 1] if genre_vector is None else np.asarray(genre_vector, dtype=np.float32).reshape(1, -1)
    user_genres = torch.tensor(genres, dtype=torch.float32)
    with torch.no_grad():
        vector = model.encode_users(user_ids, user_genres).cpu().numpy()[0]
    return vector.astype(np.float32)


def retrieve_candidates(
    model: TwoTowerModel,
    store: FeatureStore,
    index: EmbeddingIndex,
    user_id: int,
    seen: set[int],
    k: int,
    query: np.ndarray | None = None,
) -> list[tuple[int, float]]:
    vector = encode_user(model, store, user_id) if query is None else query
    return index.search(vector, k=k, exclude=seen)
