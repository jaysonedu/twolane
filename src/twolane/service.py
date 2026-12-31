from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from twolane.config import SETTINGS
from twolane.paths import ARTIFACTS_DIR
from twolane.popularity import PopularityBaseline
from twolane.prepare import load_processed
from twolane.ranker import SecondStageRanker, rank_candidates
from twolane.retrieve import retrieve_candidates
from twolane.split import seen_items
from twolane.train import load_trained


class LatencyTracker:
    def __init__(self, maxlen: int = 512) -> None:
        self.samples: deque[float] = deque(maxlen=maxlen)

    def add(self, latency_ms: float) -> None:
        self.samples.append(float(latency_ms))

    def snapshot(self) -> dict[str, float | int]:
        if not self.samples:
            return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0}
        values = np.asarray(self.samples, dtype=np.float64)
        return {
            "count": int(values.size),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
        }


class RecommenderService:
    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or ARTIFACTS_DIR
        self.tables = load_processed()
        self.items = self.tables["items"].set_index("item_id")
        self.users = self.tables["users"].set_index("user_id")
        self.seen = seen_items(self.tables["train"])
        self.popularity = PopularityBaseline().fit(self.tables["train"])
        self.model, self.store, self.index = load_trained(self.artifacts_dir)
        ranker_path = self.artifacts_dir / "ranker.joblib"
        self.ranker = SecondStageRanker.load(ranker_path) if ranker_path.exists() else None
        self.latency = LatencyTracker()
        self.offline_metrics = self._load_offline_metrics()

    def _load_offline_metrics(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for name in ["metrics_popularity.json", "metrics_two_tower.json", "metrics_ranked.json"]:
            path = self.artifacts_dir / name
            if path.exists():
                import json

                metrics[name.replace("metrics_", "").replace(".json", "")] = json.loads(
                    path.read_text(encoding="utf-8")
                )
        return metrics

    def known_user_ids(self) -> list[int]:
        return [int(uid) for uid in self.store.user_ids]

    def _item_payload(self, item_id: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        row = self.items.loc[item_id]
        payload = {
            "item_id": int(item_id),
            "title": str(row["title"]),
            "genres": str(row["genres"]),
            "year": int(row["year"]),
        }
        if extra:
            payload.update(extra)
        return payload

    def recommend(self, user_id: int, k: int = SETTINGS.default_k) -> dict[str, Any]:
        started = time.perf_counter()
        k = max(1, min(int(k), 40))
        known = user_id in self.store.user_index
        seen = set(self.seen.get(user_id, set())) if known else set()

        if not known:
            popular = self.popularity.recommend(user_id, seen, k=k)
            max_pop = max(self.popularity.scores.values()) if self.popularity.scores else 1.0
            items = [
                self._item_payload(item_id, {"score": score / max_pop, "lane": "popularity"})
                for item_id, score in popular
            ]
            result = {
                "user_id": user_id,
                "k": k,
                "cold_start": True,
                "strategy": "popularity",
                "message": "Unknown user; falling back to popularity.",
                "candidates": items,
                "items": items,
                "baseline": items,
            }
        else:
            candidates = retrieve_candidates(
                self.model,
                self.store,
                self.index,
                user_id,
                seen,
                k=SETTINGS.retrieve_k,
            )
            candidate_payload = [
                self._item_payload(item_id, {"score": score, "lane": "retrieval"})
                for item_id, score in candidates
            ]
            if self.ranker is None:
                ranked_pairs = candidates[:k]
                items = [
                    self._item_payload(item_id, {"score": score, "tower_score": score, "lane": "retrieval"})
                    for item_id, score in ranked_pairs
                ]
                strategy = "two-tower"
            else:
                ranked = rank_candidates(
                    self.ranker, user_id, candidates, self.store, self.popularity, k=k
                )
                items = [
                    self._item_payload(
                        item.item_id,
                        {
                            "score": item.score,
                            "tower_score": item.tower_score,
                            "popularity": item.popularity,
                            "genre_overlap": item.genre_overlap,
                            "lane": "ranking",
                        },
                    )
                    for item in ranked
                ]
                strategy = "two-tower+ranker"
            max_pop = max(self.popularity.scores.values()) if self.popularity.scores else 1.0
            baseline = [
                self._item_payload(item_id, {"score": score / max_pop, "lane": "popularity"})
                for item_id, score in self.popularity.recommend(user_id, seen, k=k)
            ]
            result = {
                "user_id": user_id,
                "k": k,
                "cold_start": False,
                "strategy": strategy,
                "message": "",
                "candidates": candidate_payload,
                "items": items,
                "baseline": baseline,
            }

        latency_ms = (time.perf_counter() - started) * 1000.0
        self.latency.add(latency_ms)
        result["latency_ms"] = latency_ms
        return result

    def metrics(self) -> dict[str, Any]:
        return {
            "latency": self.latency.snapshot(),
            "offline": self.offline_metrics,
            "n_users": len(self.store.user_ids),
            "n_items": len(self.store.item_ids),
        }
