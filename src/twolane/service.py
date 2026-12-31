from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from twolane.config import SETTINGS
from twolane.explain import cosine_to_match_score, match_percent, unit_interval, why_recommended
from twolane.features import split_genres
from twolane.paths import ARTIFACTS_DIR
from twolane.popularity import PopularityBaseline
from twolane.prepare import load_processed
from twolane.ranker import SecondStageRanker, rank_candidates
from twolane.retrieve import retrieve_candidates
from twolane.split import seen_items
from twolane.train import load_trained

HISTORY_LIMIT = 12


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
        self.max_popularity = max(self.popularity.scores.values()) if self.popularity.scores else 1.0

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

    def _preferred_genres(self, user_id: int) -> set[str]:
        if user_id not in self.users.index:
            return set()
        return set(split_genres(self.users.loc[user_id, "preferred_genres"]))

    def _history_genres(self, user_id: int) -> set[str]:
        genres: set[str] = set()
        for item_id in self.seen.get(user_id, set()):
            if item_id in self.items.index:
                genres.update(split_genres(self.items.loc[item_id, "genres"]))
        return genres

    def _normalized_popularity(self, item_id: int) -> float:
        raw = float(self.popularity.scores.get(item_id, 0.0))
        return unit_interval(raw / self.max_popularity if self.max_popularity else 0.0)

    def user_history(self, user_id: int, limit: int = HISTORY_LIMIT) -> list[dict[str, Any]]:
        train = self.tables["train"]
        rows = train.loc[train["user_id"] == int(user_id)].sort_values(
            ["timestamp", "item_id"], ascending=[False, True]
        )
        history: list[dict[str, Any]] = []
        for row in rows.head(max(1, int(limit))).itertuples(index=False):
            item_id = int(row.item_id)
            if item_id not in self.items.index:
                continue
            extra: dict[str, Any] = {"timestamp": int(row.timestamp)}
            if hasattr(row, "rating"):
                extra["rating"] = float(row.rating)
            if hasattr(row, "click"):
                extra["click"] = int(row.click)
            history.append(self._item_payload(item_id, extra))
        return history

    def user_profile(self, user_id: int) -> dict[str, Any]:
        known = int(user_id) in self.store.user_index
        profile: dict[str, Any] = {
            "user_id": int(user_id),
            "known": known,
            "history": self.user_history(user_id) if known else [],
        }
        if int(user_id) in self.users.index:
            row = self.users.loc[int(user_id)]
            profile["age_bucket"] = str(row["age_bucket"])
            profile["preferred_genres"] = str(row["preferred_genres"])
        else:
            profile["age_bucket"] = ""
            profile["preferred_genres"] = ""
        return profile

    def _explain_fields(
        self,
        item_id: int,
        *,
        user_id: int,
        lane: str,
        score: float,
        raw_score: float,
        match_score: float,
        tower_score: float | None = None,
        popularity: float | None = None,
        genre_overlap: float | None = None,
        cold_start: bool = False,
    ) -> dict[str, Any]:
        pop = self._normalized_popularity(item_id) if popularity is None else unit_interval(popularity)
        extra: dict[str, Any] = {
            "score": float(score),
            "raw_score": float(raw_score),
            "match_score": unit_interval(match_score),
            "match_percent": match_percent(match_score),
            "why": why_recommended(
                str(self.items.loc[item_id, "genres"]),
                self._history_genres(user_id),
                self._preferred_genres(user_id),
                tower_match=None if tower_score is None else cosine_to_match_score(tower_score),
                popularity=pop,
                cold_start=cold_start,
                lane=lane,
            ),
            "lane": lane,
            "popularity": pop,
        }
        if tower_score is not None:
            extra["tower_score"] = float(tower_score)
        if genre_overlap is not None:
            extra["genre_overlap"] = float(genre_overlap)
        return extra

    def recommend(self, user_id: int, k: int = SETTINGS.default_k) -> dict[str, Any]:
        started = time.perf_counter()
        k = max(1, min(int(k), 40))
        known = user_id in self.store.user_index
        seen = set(self.seen.get(user_id, set())) if known else set()
        history = self.user_history(user_id) if known else []

        if not known:
            popular = self.popularity.recommend(user_id, seen, k=k)
            items = []
            for item_id, score in popular:
                match = unit_interval(score / self.max_popularity if self.max_popularity else 0.0)
                items.append(
                    self._item_payload(
                        item_id,
                        self._explain_fields(
                            item_id,
                            user_id=user_id,
                            lane="popularity",
                            score=match,
                            raw_score=float(score),
                            match_score=match,
                            popularity=match,
                            cold_start=True,
                        ),
                    )
                )
            result = {
                "user_id": user_id,
                "k": k,
                "cold_start": True,
                "strategy": "popularity",
                "message": "Unknown user; falling back to popularity.",
                "history": history,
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
            candidate_payload = []
            for item_id, score in candidates:
                match = cosine_to_match_score(score)
                candidate_payload.append(
                    self._item_payload(
                        item_id,
                        self._explain_fields(
                            item_id,
                            user_id=user_id,
                            lane="retrieval",
                            score=float(score),
                            raw_score=float(score),
                            match_score=match,
                            tower_score=float(score),
                        ),
                    )
                )
            if self.ranker is None:
                ranked_pairs = candidates[:k]
                items = []
                for item_id, score in ranked_pairs:
                    match = cosine_to_match_score(score)
                    items.append(
                        self._item_payload(
                            item_id,
                            self._explain_fields(
                                item_id,
                                user_id=user_id,
                                lane="retrieval",
                                score=float(score),
                                raw_score=float(score),
                                match_score=match,
                                tower_score=float(score),
                            ),
                        )
                    )
                strategy = "two-tower"
            else:
                ranked = rank_candidates(
                    self.ranker, user_id, candidates, self.store, self.popularity, k=k
                )
                items = []
                for item in ranked:
                    match = cosine_to_match_score(item.tower_score)
                    items.append(
                        self._item_payload(
                            item.item_id,
                            self._explain_fields(
                                item.item_id,
                                user_id=user_id,
                                lane="ranking",
                                score=float(item.score),
                                raw_score=float(item.tower_score),
                                match_score=match,
                                tower_score=float(item.tower_score),
                                popularity=float(item.popularity),
                                genre_overlap=float(item.genre_overlap),
                            ),
                        )
                    )
                strategy = "two-tower+ranker"
            baseline = []
            for item_id, score in self.popularity.recommend(user_id, seen, k=k):
                match = unit_interval(score / self.max_popularity if self.max_popularity else 0.0)
                baseline.append(
                    self._item_payload(
                        item_id,
                        self._explain_fields(
                            item_id,
                            user_id=user_id,
                            lane="popularity",
                            score=match,
                            raw_score=float(score),
                            match_score=match,
                            popularity=match,
                        ),
                    )
                )
            result = {
                "user_id": user_id,
                "k": k,
                "cold_start": False,
                "strategy": strategy,
                "message": "",
                "history": history,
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
