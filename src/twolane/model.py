from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Tower(nn.Module):
    def __init__(self, n_ids: int, n_genres: int, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.id_embedding = nn.Embedding(n_ids, embed_dim)
        self.genre_proj = nn.Linear(n_genres, embed_dim, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        nn.init.normal_(self.id_embedding.weight, std=0.05)

    def forward(self, ids: torch.Tensor, genres: torch.Tensor) -> torch.Tensor:
        features = torch.cat([self.id_embedding(ids), self.genre_proj(genres)], dim=-1)
        return F.normalize(self.mlp(features), dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_genres: int,
        embed_dim: int = 32,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.user_tower = Tower(n_users, n_genres, embed_dim, hidden_dim)
        self.item_tower = Tower(n_items, n_genres, embed_dim, hidden_dim)
        self.embed_dim = embed_dim

    def encode_users(self, user_ids: torch.Tensor, user_genres: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_ids, user_genres)

    def encode_items(self, item_ids: torch.Tensor, item_genres: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_ids, item_genres)

    def forward(
        self,
        user_ids: torch.Tensor,
        user_genres: torch.Tensor,
        item_ids: torch.Tensor,
        item_genres: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_users(user_ids, user_genres), self.encode_items(item_ids, item_genres)


def sampled_softmax_loss(
    user_vectors: torch.Tensor,
    item_vectors: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """In-batch sampled softmax: each row's matching item is the positive."""
    logits = user_vectors @ item_vectors.T / temperature
    labels = torch.arange(user_vectors.size(0), device=user_vectors.device)
    return F.cross_entropy(logits, labels)
