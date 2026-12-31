from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    embed_dim: int = 32
    hidden_dim: int = 64
    batch_size: int = 256
    epochs: int = 12
    learning_rate: float = 1e-3
    temperature: float = 0.07
    retrieve_k: int = 40
    default_k: int = 10
    positive_rating: float = 3.5
    min_user_interactions: int = 3


SETTINGS = Settings()
