from __future__ import annotations

from pathlib import Path

import numpy as np


class EmbeddingIndex:
    """Brute-force inner-product index over L2-normalized item vectors."""

    def __init__(self, item_ids: np.ndarray, embeddings: np.ndarray) -> None:
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be 2-D")
        if len(item_ids) != embeddings.shape[0]:
            raise ValueError("item_ids and embeddings length mismatch")
        self.item_ids = np.asarray(item_ids, dtype=np.int64)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-8, None)
        self.embeddings = (embeddings / norms).astype(np.float32)
        self.id_to_row = {int(item_id): idx for idx, item_id in enumerate(self.item_ids.tolist())}

    def search(
        self,
        query: np.ndarray,
        k: int,
        exclude: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        vector = np.asarray(query, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        scores = self.embeddings @ vector
        exclude = exclude or set()
        ranked = np.argsort(-scores)
        results: list[tuple[int, float]] = []
        for row in ranked.tolist():
            item_id = int(self.item_ids[row])
            if item_id in exclude:
                continue
            results.append((item_id, float(scores[row])))
            if len(results) >= k:
                break
        return results

    def vector_for(self, item_id: int) -> np.ndarray:
        if int(item_id) not in self.id_to_row:
            raise KeyError(f"unknown item_id {item_id}")
        return self.embeddings[self.id_to_row[int(item_id)]]

    def neighbors(
        self,
        item_id: int,
        k: int,
        exclude: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        blocked = set(exclude or set())
        blocked.add(int(item_id))
        return self.search(self.vector_for(item_id), k=k, exclude=blocked)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, item_ids=self.item_ids, embeddings=self.embeddings)

    @classmethod
    def load(cls, path: Path) -> EmbeddingIndex:
        payload = np.load(path)
        return cls(payload["item_ids"], payload["embeddings"])
