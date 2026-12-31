from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from twolane.config import SETTINGS
from twolane.prepare import load_processed
from twolane.features import FeatureStore, build_feature_store
from twolane.index import EmbeddingIndex
from twolane.model import TwoTowerModel, sampled_softmax_loss
from twolane.paths import ARTIFACTS_DIR
from twolane.prepare import prepare


def _positive_pairs(train: pd.DataFrame) -> pd.DataFrame:
    mask = (train["click"] == 1) | (train["rating"] >= SETTINGS.positive_rating)
    positives = train.loc[mask, ["user_id", "item_id"]].drop_duplicates()
    if positives.empty:
        return train.loc[:, ["user_id", "item_id"]].drop_duplicates()
    return positives.reset_index(drop=True)


def _tensors(store: FeatureStore, pairs: pd.DataFrame) -> TensorDataset:
    user_rows = [store.user_index[int(uid)] for uid in pairs["user_id"].tolist()]
    item_rows = [store.item_index[int(iid)] for iid in pairs["item_id"].tolist()]
    user_ids = torch.tensor(user_rows, dtype=torch.long)
    item_ids = torch.tensor(item_rows, dtype=torch.long)
    user_genres = torch.tensor(store.user_genre_matrix[user_rows], dtype=torch.float32)
    item_genres = torch.tensor(store.item_genre_matrix[item_rows], dtype=torch.float32)
    return TensorDataset(user_ids, user_genres, item_ids, item_genres)


def train_two_tower(
    source: str = "sample",
    artifacts_dir: Path | None = None,
    epochs: int | None = None,
) -> dict[str, float | int | str]:
    prepare(source=source)
    tables = load_processed()
    store = build_feature_store(tables["users"], tables["items"])
    pairs = _positive_pairs(tables["train"])

    torch.manual_seed(SETTINGS.seed)
    np.random.seed(SETTINGS.seed)
    model = TwoTowerModel(
        n_users=store.n_users,
        n_items=store.n_items,
        n_genres=store.n_genres,
        embed_dim=SETTINGS.embed_dim,
        hidden_dim=SETTINGS.hidden_dim,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS.learning_rate)
    loader = DataLoader(
        _tensors(store, pairs),
        batch_size=SETTINGS.batch_size,
        shuffle=True,
        drop_last=False,
    )

    n_epochs = SETTINGS.epochs if epochs is None else epochs
    model.train()
    last_loss = 0.0
    for _ in range(n_epochs):
        epoch_losses: list[float] = []
        for user_ids, user_genres, item_ids, item_genres in loader:
            if user_ids.size(0) < 2:
                continue
            optimizer.zero_grad()
            user_vec, item_vec = model(user_ids, user_genres, item_ids, item_genres)
            loss = sampled_softmax_loss(user_vec, item_vec, temperature=SETTINGS.temperature)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        last_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

    out = artifacts_dir or ARTIFACTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        item_ids = torch.arange(store.n_items, dtype=torch.long)
        item_genres = torch.tensor(store.item_genre_matrix, dtype=torch.float32)
        item_embeddings = model.encode_items(item_ids, item_genres).cpu().numpy()

    index = EmbeddingIndex(np.array(store.item_ids, dtype=np.int64), item_embeddings)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_users": store.n_users,
            "n_items": store.n_items,
            "n_genres": store.n_genres,
            "embed_dim": SETTINGS.embed_dim,
            "hidden_dim": SETTINGS.hidden_dim,
            "user_ids": store.user_ids,
            "item_ids": store.item_ids,
            "genres": store.genres,
        },
        out / "two_tower.pt",
    )
    index.save(out / "item_index.npz")
    np.savez(
        out / "genre_matrices.npz",
        user_genre_matrix=store.user_genre_matrix,
        item_genre_matrix=store.item_genre_matrix,
    )
    summary = {
        "model": "two-tower",
        "source": source,
        "epochs": n_epochs,
        "n_pairs": int(len(pairs)),
        "final_loss": last_loss,
        "embed_dim": SETTINGS.embed_dim,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_trained(artifacts_dir: Path | None = None) -> tuple[TwoTowerModel, FeatureStore, EmbeddingIndex]:
    root = artifacts_dir or ARTIFACTS_DIR
    weights_path = root / "two_tower.pt"
    if not weights_path.exists():
        raise FileNotFoundError("trained weights missing. Run python -m twolane train first.")
    payload = torch.load(weights_path, map_location="cpu", weights_only=False)
    model = TwoTowerModel(
        n_users=int(payload["n_users"]),
        n_items=int(payload["n_items"]),
        n_genres=int(payload["n_genres"]),
        embed_dim=int(payload["embed_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()

    tables = load_processed()
    store = build_feature_store(tables["users"], tables["items"])
    index = EmbeddingIndex.load(root / "item_index.npz")
    return model, store, index
