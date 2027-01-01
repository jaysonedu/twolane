from __future__ import annotations

import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from twolane.beyond_accuracy import evaluate_beyond_accuracy
from twolane.catalog import catalog_stats, genre_browse, item_record, search_catalog, year_browse
from twolane.cold_start import ColdStartStore
from twolane.config import SETTINGS
from twolane.diversity import (
    SWEEP_STRENGTHS,
    genre_jaccard,
    intra_list_diversity,
    lambda_for_strength,
    make_similarity,
    mmr_rerank,
    normalize_similarity,
    rerank_by_strength,
    tradeoff_report,
)
from twolane.explain import (
    cosine_to_match_score,
    explanation_factors,
    match_percent,
    unit_interval,
    why_recommended,
    why_similar,
)
from twolane.features import split_genres
from twolane.feedback import FeedbackStore
from twolane.group import group_rank, normalize_aggregation, normalize_member_scores, validate_group
from twolane.notes import TitleNoteStore
from twolane.queue import RecommendationQueueStore
from twolane.recent import RecentlyViewedStore
from twolane.searches import SavedSearchStore
from twolane.rec_history import RecommendationHistory
from twolane.taste import TasteStore
from twolane.watchlist import WatchlistStore
from twolane.whatif import MAX_EDITS, compare_lists, shift_genres, shift_query
from twolane.paths import ARTIFACTS_DIR, PROCESSED_DIR
from twolane.popularity import PopularityBaseline
from twolane.prepare import load_processed
from twolane.ranker import SecondStageRanker, rank_candidates
from twolane.retrieve import encode_user, retrieve_candidates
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
    def __init__(
        self,
        artifacts_dir: Path | None = None,
        feedback_path: Path | None = None,
        history_path: Path | None = None,
        watchlist_path: Path | None = None,
        taste_path: Path | None = None,
        cold_start_path: Path | None = None,
        notes_path: Path | None = None,
        recent_path: Path | None = None,
        searches_path: Path | None = None,
        queue_path: Path | None = None,
    ) -> None:
        self.artifacts_dir = artifacts_dir or ARTIFACTS_DIR
        self.feedback = FeedbackStore(feedback_path or (self.artifacts_dir / "feedback.jsonl"))
        self.recommendation_history = RecommendationHistory(
            history_path or (self.artifacts_dir / "recommendation_history.jsonl")
        )
        self.watchlist = WatchlistStore(watchlist_path or (self.artifacts_dir / "watchlist.jsonl"))
        self.taste = TasteStore(taste_path or (self.artifacts_dir / "taste.json"))
        self.cold_start = ColdStartStore(cold_start_path or (self.artifacts_dir / "cold_start.json"))
        self.notes = TitleNoteStore(notes_path or (self.artifacts_dir / "notes.json"))
        self.recent = RecentlyViewedStore(recent_path or (self.artifacts_dir / "recent.json"))
        self.saved_searches = SavedSearchStore(searches_path or (self.artifacts_dir / "saved_searches.json"))
        self.queues = RecommendationQueueStore(queue_path or (self.artifacts_dir / "recommendation_queue.json"))
        self.tables = load_processed()
        self.items = self.tables["items"].set_index("item_id")
        self.users = self.tables["users"].set_index("user_id")
        self.seen = seen_items(self.tables["train"])
        self.item_genres = {int(i): str(g) for i, g in self.items["genres"].items()}
        self.popularity = PopularityBaseline().fit(self.tables["train"])
        self.model, self.store, self.index = load_trained(self.artifacts_dir)
        self._base_user_genre_matrix = np.array(self.store.user_genre_matrix, copy=True)
        ranker_path = self.artifacts_dir / "ranker.joblib"
        self.ranker = SecondStageRanker.load(ranker_path) if ranker_path.exists() else None
        self.latency = LatencyTracker()
        self.offline_metrics = self._load_offline_metrics()
        self.max_popularity = max(self.popularity.scores.values()) if self.popularity.scores else 1.0
        self._user_vectors: dict[int, np.ndarray] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self._beyond_accuracy: dict[int, dict[str, Any]] = {}
        for saved_id in self.taste.all_user_ids():
            self._sync_user_taste(saved_id)

    def _genre_vector(self, genres: set[str]) -> np.ndarray:
        vector = np.zeros(self.store.n_genres, dtype=np.float32)
        index = {name: idx for idx, name in enumerate(self.store.genres)}
        for name in genres:
            if name in index:
                vector[index[name]] = 1.0
        return vector

    def _sync_user_taste(self, user_id: int) -> None:
        if int(user_id) not in self.store.user_index:
            return
        row = self.store.user_index[int(user_id)]
        vector = self._genre_vector(self._preferred_genres(int(user_id)))
        if not np.array_equal(self.store.user_genre_matrix[row], vector):
            self.store.user_genre_matrix[row] = vector
            self._user_vectors.pop(int(user_id), None)

    def user_vector(self, user_id: int) -> np.ndarray:
        cached = self._user_vectors.get(int(user_id))
        if cached is not None:
            self.cache_hits += 1
            return cached
        self._sync_user_taste(int(user_id))
        vector = encode_user(self.model, self.store, int(user_id))
        preferred_ids = [item_id for item_id in self._preferred_item_ids(int(user_id)) if item_id in self.index.id_to_row]
        if preferred_ids:
            seed = np.mean([self.index.vector_for(item_id) for item_id in preferred_ids], axis=0)
            blended = (0.65 * vector) + (0.35 * seed.astype(np.float32))
            norm = float(np.linalg.norm(blended))
            if norm > 0:
                blended = blended / norm
            vector = blended.astype(np.float32)
        self._user_vectors[int(user_id)] = vector
        self.cache_misses += 1
        return vector

    def readiness(self) -> dict[str, Any]:
        checks = {
            "processed": (PROCESSED_DIR / "train.csv").exists(),
            "two_tower": (self.artifacts_dir / "two_tower.pt").exists(),
            "item_index": (self.artifacts_dir / "item_index.npz").exists(),
            "ranker": (self.artifacts_dir / "ranker.joblib").exists(),
        }
        ready = all(checks.values())
        return {
            "status": "ready" if ready else "not_ready",
            "checks": checks,
            "n_users": len(self.store.user_ids),
            "n_items": len(self.store.item_ids),
        }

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

    def catalog_genres(self) -> list[str]:
        return list(self.store.genres)

    def catalog_page(
        self,
        *,
        query: str | None = None,
        genre: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        limit: int = 20,
        offset: int = 0,
        sort: str | None = None,
    ) -> dict[str, Any]:
        page = search_catalog(
            self.tables["items"],
            query=query,
            genre=self.normalize_genre(genre) if genre else None,
            year_min=year_min,
            year_max=year_max,
            limit=limit,
            offset=offset,
            sort=sort,
        )
        for row in page["items"]:
            row["popularity"] = self._normalized_popularity(int(row["item_id"]))
        return page

    def catalog_overview(self) -> dict[str, Any]:
        return catalog_stats(self.tables["users"], self.tables["items"], self.tables["train"])

    def catalog_genres_browse(self) -> dict[str, Any]:
        return genre_browse(self.tables["items"])

    def catalog_years_browse(self) -> dict[str, Any]:
        return year_browse(self.tables["items"])

    def item_detail(self, item_id: int) -> dict[str, Any]:
        return item_record(
            self.items,
            item_id,
            popularity=self.popularity,
            train=self.tables["train"],
        )

    def title_detail(self, item_id: int, k: int = 6) -> dict[str, Any]:
        payload = self.item_detail(item_id)
        neighbors = self.similar(int(item_id), k=k)
        payload["k"] = int(neighbors["k"])
        payload["similar"] = neighbors["items"]
        payload["actions"] = [
            "like",
            "hide",
            "save",
            "prefer",
            "seed",
            "note",
            "why",
            "browse_genre",
        ]
        return payload

    def user_recent(self, user_id: int) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for row in self.recent.for_user(int(user_id)):
            item_id = int(row["item_id"])
            extra = {"timestamp": int(row["timestamp"])}
            if item_id in self.items.index:
                items.append(self._item_payload(item_id, extra))
            else:
                items.append({"item_id": item_id, "title": "", "genres": "", "year": 0, **extra})
        return {"user_id": int(user_id), "items": items, "n": len(items)}

    def record_recent(self, user_id: int, item_id: int) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        recorded = self.recent.record(int(user_id), int(item_id))
        payload = self.user_recent(int(user_id))
        payload["ok"] = True
        payload["event"] = recorded
        payload["item"] = self.item_detail(int(item_id))
        return payload

    def _queue_payload(self, user_id: int) -> dict[str, Any]:
        saved = self.queues.get(int(user_id))
        if saved is None:
            return {
                "user_id": int(user_id),
                "k": 0,
                "index": 0,
                "n": 0,
                "position": 0,
                "items": [],
                "current": None,
            }
        items = [
            self._item_payload(item_id)
            for item_id in saved["item_ids"]
            if item_id in self.items.index
        ]
        index = int(saved["index"]) if items else 0
        if items:
            index = max(0, min(index, len(items) - 1))
        current = items[index] if items else None
        return {
            "user_id": int(user_id),
            "k": int(saved["k"]),
            "index": index,
            "n": len(items),
            "position": (index + 1) if items else 0,
            "items": items,
            "current": current,
        }

    def user_queue(self, user_id: int, k: int = 6, *, refresh: bool = False) -> dict[str, Any]:
        size = max(1, min(int(k), 8))
        saved = self.queues.get(int(user_id))
        if refresh or saved is None or int(saved.get("k") or 0) != size or not saved.get("item_ids"):
            ranked = self.recommend(user_id=int(user_id), k=size)
            item_ids = [int(item["item_id"]) for item in ranked.get("items") or []]
            self.queues.put(int(user_id), item_ids, k=size, index=0)
        return self._queue_payload(int(user_id))

    def step_queue(self, user_id: int, delta: int) -> dict[str, Any]:
        if self.queues.get(int(user_id)) is None:
            self.user_queue(int(user_id))
        self.queues.step(int(user_id), int(delta))
        return self._queue_payload(int(user_id))

    def view_queue_title(self, user_id: int) -> dict[str, Any]:
        payload = self._queue_payload(int(user_id))
        current = payload.get("current")
        if current is None:
            payload = self.user_queue(int(user_id))
            current = payload.get("current")
        if current is None:
            raise KeyError(f"no recommendation queue for user {user_id}")
        viewed = self.record_recent(int(user_id), int(current["item_id"]))
        result = self._queue_payload(int(user_id))
        result["ok"] = True
        result["viewed"] = viewed["item"]
        result["recent"] = viewed["items"]
        return result

    def user_saved_searches(self, user_id: int) -> dict[str, Any]:
        items = self.saved_searches.for_user(int(user_id))
        return {"user_id": int(user_id), "items": items, "n": len(items)}

    def save_search(
        self,
        user_id: int,
        *,
        query: str | None = None,
        genre: str | None = None,
        sort: str | None = None,
    ) -> dict[str, Any]:
        genre_name = self.normalize_genre(genre) if genre else None
        recorded = self.saved_searches.save(
            int(user_id),
            query=query,
            genre=genre_name,
            sort=sort,
        )
        payload = self.user_saved_searches(int(user_id))
        payload["ok"] = True
        payload["search"] = recorded
        return payload

    def run_saved_search(self, user_id: int, search_id: int, *, limit: int = 8) -> dict[str, Any]:
        saved = self.saved_searches.get(int(user_id), int(search_id))
        if saved is None:
            raise KeyError(f"unknown saved search {search_id}")
        page = self.catalog_page(
            query=saved["query"] or None,
            genre=saved["genre"] or None,
            sort=saved["sort"] or None,
            limit=limit,
        )
        return {
            "user_id": int(user_id),
            "search": saved,
            "page": page,
        }

    def delete_saved_search(self, user_id: int, search_id: int) -> dict[str, Any]:
        removed = self.saved_searches.delete(int(user_id), int(search_id))
        if not removed:
            raise KeyError(f"unknown saved search {search_id}")
        payload = self.user_saved_searches(int(user_id))
        payload["ok"] = True
        payload["removed"] = True
        return payload

    def normalize_genre(self, genre: str | None) -> str | None:
        if genre is None:
            return None
        text = str(genre).strip()
        if not text or text.lower() == "all":
            return None
        for name in self.store.genres:
            if name.lower() == text.lower():
                return name
        return text

    def item_matches_genre(self, item_id: int, genre: str | None) -> bool:
        if not genre:
            return True
        if item_id not in self.items.index:
            return False
        names = {name.lower() for name in split_genres(self.items.loc[item_id, "genres"])}
        return genre.lower() in names

    def item_matches_year(
        self,
        item_id: int,
        year_min: int | None,
        year_max: int | None,
    ) -> bool:
        if year_min is None and year_max is None:
            return True
        if item_id not in self.items.index:
            return False
        year = int(self.items.loc[item_id, "year"])
        if year_min is not None and year < int(year_min):
            return False
        if year_max is not None and year > int(year_max):
            return False
        return True

    def _filter_pairs(
        self,
        pairs: list[tuple[int, float]],
        genre: str | None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> list[tuple[int, float]]:
        filtered = pairs
        if genre:
            filtered = [(item_id, score) for item_id, score in filtered if self.item_matches_genre(item_id, genre)]
        if year_min is not None or year_max is not None:
            filtered = [
                (item_id, score)
                for item_id, score in filtered
                if self.item_matches_year(item_id, year_min, year_max)
            ]
        return filtered

    def _item_similarity(self, left: int, right: int) -> float:
        if left in self.index.id_to_row and right in self.index.id_to_row:
            return float(np.dot(self.index.vector_for(left), self.index.vector_for(right)))
        if left in self.items.index and right in self.items.index:
            return genre_jaccard(str(self.items.loc[left, "genres"]), str(self.items.loc[right, "genres"]))
        return 0.0

    def _similarity_fn(self, mode: str):
        def cosine(left: int, right: int) -> float | None:
            if left in self.index.id_to_row and right in self.index.id_to_row:
                return float(np.dot(self.index.vector_for(left), self.index.vector_for(right)))
            return None

        return make_similarity(mode, self.item_genres, cosine)

    def _diversify_payloads(
        self,
        items: list[dict[str, Any]],
        k: int,
        lambda_: float,
        control: tuple[float, str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if not items:
            return items
        if control is not None:
            strength, mode, report = control
            scored = [(int(item["item_id"]), float(item.get("score", 0.0))) for item in items]
            order = rerank_by_strength(scored, self._similarity_fn(mode), k, strength)
            report.update(tradeoff_report(scored, order, self.item_genres, k))
            by_id = {int(item["item_id"]): item for item in items}
            return [by_id[item_id] for item_id in order]
        order = mmr_rerank(
            [int(item["item_id"]) for item in items],
            [float(item.get("score", 0.0)) for item in items],
            self._item_similarity,
            k=k,
            lambda_=lambda_,
        )
        by_id = {int(item["item_id"]): item for item in items}
        return [by_id[item_id] for item_id in order if item_id in by_id]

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

    def _catalog_preferred_genres(self, user_id: int) -> set[str]:
        if user_id not in self.users.index:
            return set()
        return set(split_genres(self.users.loc[user_id, "preferred_genres"]))

    def _preferred_item_ids(self, user_id: int) -> list[int]:
        saved = self.taste.get(int(user_id))
        if saved is None:
            return []
        return [int(item_id) for item_id in saved["preferred_item_ids"] if int(item_id) in self.items.index]

    def _preferred_genres(self, user_id: int) -> set[str]:
        saved = self.taste.get(int(user_id))
        if saved is None:
            genres = self._catalog_preferred_genres(user_id)
        else:
            genres = {str(name) for name in saved["preferred_genres"]}
        for item_id in self._preferred_item_ids(user_id):
            genres.update(split_genres(self.items.loc[item_id, "genres"]))
        return genres

    def _history_genres(self, user_id: int) -> set[str]:
        genres: set[str] = set()
        for item_id in self.seen.get(user_id, set()):
            if item_id in self.items.index:
                genres.update(split_genres(self.items.loc[item_id, "genres"]))
        return genres

    def user_genre_profile(self, user_id: int) -> dict[str, Any]:
        known = int(user_id) in self.store.user_index
        counts: dict[str, int] = {}
        history_ids = sorted(int(item_id) for item_id in self.seen.get(int(user_id), set()))
        for item_id in history_ids:
            if item_id not in self.items.index:
                continue
            for genre in split_genres(self.items.loc[item_id, "genres"]):
                counts[genre] = counts.get(genre, 0) + 1
        n_history = len(history_ids)
        genres = [
            {
                "genre": name,
                "n_titles": counts[name],
                "share": (counts[name] / n_history) if n_history else 0.0,
            }
            for name in sorted(counts, key=lambda item: (-counts[item], item))
        ]
        return {
            "user_id": int(user_id),
            "known": known,
            "n_history": n_history,
            "n_genres": len(genres),
            "top_genres": genres[:5],
            "genres": genres,
        }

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
            "feedback": self.user_feedback(user_id),
        }
        if int(user_id) in self.users.index:
            row = self.users.loc[int(user_id)]
            profile["age_bucket"] = str(row["age_bucket"])
            profile["preferred_genres"] = str(row["preferred_genres"])
        else:
            profile["age_bucket"] = ""
            profile["preferred_genres"] = ""
        taste = self.user_taste(int(user_id))
        profile["preferred_genres"] = "|".join(taste["preferred_genres"])
        profile["preferred_item_ids"] = taste["preferred_item_ids"]
        profile["taste_edited"] = taste["edited"]
        return profile

    def user_taste(self, user_id: int) -> dict[str, Any]:
        saved = self.taste.get(int(user_id))
        catalog_genres = sorted(self._catalog_preferred_genres(int(user_id)))
        if saved is None:
            genres = catalog_genres
            item_ids: list[int] = []
            edited = False
        else:
            genres = list(saved["preferred_genres"])
            item_ids = [int(item_id) for item_id in saved["preferred_item_ids"] if int(item_id) in self.items.index]
            edited = True
        titles = [self._item_payload(item_id) for item_id in item_ids]
        return {
            "user_id": int(user_id),
            "known": int(user_id) in self.store.user_index,
            "edited": edited,
            "catalog_genres": catalog_genres,
            "preferred_genres": genres,
            "preferred_item_ids": item_ids,
            "preferred_titles": titles,
            "available_genres": list(self.store.genres),
        }

    def save_taste(
        self,
        user_id: int,
        preferred_genres: list[str],
        preferred_item_ids: list[int],
    ) -> dict[str, Any]:
        allowed = {name.lower(): name for name in self.store.genres}
        genres: list[str] = []
        for name in preferred_genres:
            key = str(name).strip().lower()
            if not key:
                continue
            if key not in allowed:
                raise ValueError(f"unknown genre {name!r}")
            canonical = allowed[key]
            if canonical not in genres:
                genres.append(canonical)
        item_ids: list[int] = []
        for item_id in preferred_item_ids:
            value = int(item_id)
            if value not in self.items.index:
                raise KeyError(f"unknown item_id {value}")
            if value not in item_ids:
                item_ids.append(value)
        if len(item_ids) > 8:
            raise ValueError("taste profile accepts at most 8 preferred titles")
        self.taste.put(int(user_id), genres, item_ids)
        self._sync_user_taste(int(user_id))
        self._user_vectors.pop(int(user_id), None)
        return self.user_taste(int(user_id))

    def user_feedback(self, user_id: int, limit: int = 20) -> list[dict[str, Any]]:
        rows = []
        for event in self.feedback.for_user(user_id, limit=limit):
            item_id = int(event["item_id"])
            extra = {
                "event": event["event"],
                "timestamp": int(event["timestamp"]),
            }
            if item_id in self.items.index:
                rows.append(self._item_payload(item_id, extra))
            else:
                rows.append({"item_id": item_id, **extra})
        return rows

    def _note_payload(self, user_id: int, item_id: int, note: str, timestamp: int) -> dict[str, Any]:
        extra = {"note": note, "timestamp": int(timestamp)}
        if int(item_id) in self.items.index:
            return self._item_payload(int(item_id), extra)
        return {"item_id": int(item_id), "title": "", "genres": "", "year": 0, **extra}

    def user_notes(self, user_id: int) -> dict[str, Any]:
        items = [
            self._note_payload(user_id, int(row["item_id"]), str(row["note"]), int(row["timestamp"]))
            for row in self.notes.for_user(int(user_id))
        ]
        return {"user_id": int(user_id), "items": items, "n": len(items)}

    def user_note(self, user_id: int, item_id: int) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        saved = self.notes.get(int(user_id), int(item_id))
        payload = self._item_payload(int(item_id))
        payload["user_id"] = int(user_id)
        payload["note"] = "" if saved is None else str(saved["note"])
        payload["timestamp"] = 0 if saved is None else int(saved["timestamp"])
        payload["saved"] = saved is not None
        return payload

    def save_note(self, user_id: int, item_id: int, note: str) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        recorded = self.notes.put(int(user_id), int(item_id), note)
        payload = self.user_notes(int(user_id))
        payload["ok"] = True
        payload["saved"] = True
        payload["event"] = recorded
        payload["item"] = self.user_note(int(user_id), int(item_id))
        return payload

    def clear_note(self, user_id: int, item_id: int) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        removed = self.notes.delete(int(user_id), int(item_id))
        payload = self.user_notes(int(user_id))
        payload["ok"] = True
        payload["saved"] = False
        payload["removed"] = removed
        return payload

    def user_watchlist(self, user_id: int) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for item_id in self.watchlist.item_ids(user_id):
            if item_id in self.items.index:
                items.append(self._item_payload(item_id))
            else:
                items.append({"item_id": item_id, "title": "", "genres": "", "year": 0})
        return {"user_id": int(user_id), "items": items, "n": len(items)}

    def add_watchlist(self, user_id: int, item_id: int) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        recorded = self.watchlist.add(user_id, item_id)
        payload = self.user_watchlist(user_id)
        payload["ok"] = True
        payload["event"] = recorded
        payload["saved"] = True
        return payload

    def remove_watchlist(self, user_id: int, item_id: int) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        recorded = self.watchlist.remove(user_id, item_id)
        payload = self.user_watchlist(user_id)
        payload["ok"] = True
        payload["event"] = recorded
        payload["saved"] = False
        return payload

    def watchlist_similar(self, user_id: int, item_id: int, k: int = 8) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        if not self.watchlist.contains(int(user_id), int(item_id)):
            raise KeyError(f"item_id {item_id} is not on the watchlist")
        payload = self.similar(int(item_id), k=k)
        payload["user_id"] = int(user_id)
        payload["saved"] = True
        payload["source"] = "watchlist"
        return payload

    def record_feedback(self, user_id: int, item_id: int, event: str) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        recorded = self.feedback.record(user_id, item_id, event)
        return {
            "ok": True,
            "event": recorded,
            "blocked": int(item_id) in self.feedback.blocked_items(user_id),
        }

    def user_hidden(self, user_id: int) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for event in self.feedback.hidden_events(int(user_id)):
            item_id = int(event["item_id"])
            extra = {"event": "hide", "timestamp": int(event["timestamp"])}
            if item_id in self.items.index:
                items.append(self._item_payload(item_id, extra))
            else:
                items.append({"item_id": item_id, "title": "", "genres": "", "year": 0, **extra})
        return {"user_id": int(user_id), "items": items, "n": len(items)}

    def restore_hidden(self, user_id: int, item_id: int) -> dict[str, Any]:
        if int(item_id) not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        hidden_ids = {int(event["item_id"]) for event in self.feedback.hidden_events(int(user_id))}
        if int(item_id) not in hidden_ids:
            raise ValueError(f"item_id {item_id} is not hidden")
        recorded = self.feedback.record(int(user_id), int(item_id), "restore")
        payload = self.user_hidden(int(user_id))
        payload["ok"] = True
        payload["event"] = recorded
        payload["restored"] = True
        payload["blocked"] = int(item_id) in self.feedback.blocked_items(int(user_id))
        return payload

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
            "factors": explanation_factors(
                str(self.items.loc[item_id, "genres"]),
                self._history_genres(user_id),
                self._preferred_genres(user_id),
                tower_match=None if tower_score is None else cosine_to_match_score(tower_score),
                popularity=pop,
                genre_overlap=genre_overlap,
                ranker_score=score if lane == "ranking" else None,
                cold_start=cold_start,
                already_seen=item_id in self.seen.get(user_id, set()),
            ),
        }
        if tower_score is not None:
            extra["tower_score"] = float(tower_score)
        if genre_overlap is not None:
            extra["genre_overlap"] = float(genre_overlap)
        return extra

    def _popularity_payloads(
        self,
        user_id: int,
        seen: set[int],
        k: int,
        genre: str | None,
        *,
        cold_start: bool,
        year_min: int | None = None,
        year_max: int | None = None,
        diversify: bool = False,
        mmr_lambda: float = 0.7,
        control: tuple[float, str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        pool_k = len(self.popularity.ranked_items) if (genre or year_min is not None or year_max is not None) else k
        if control is not None and pool_k == k:
            pool_k = max(k, SETTINGS.retrieve_k)
        popular = self._filter_pairs(
            self.popularity.recommend(user_id, seen, k=pool_k),
            genre,
            year_min,
            year_max,
        )[: max(k, SETTINGS.retrieve_k) if diversify else k]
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
                        cold_start=cold_start,
                    ),
                )
            )
        if diversify:
            items = self._diversify_payloads(items, k, mmr_lambda, control)
        return items[:k]

    def user_cold_start(self, user_id: int) -> dict[str, Any]:
        item_ids = [item_id for item_id in self.cold_start.get(int(user_id)) if item_id in self.items.index]
        return {
            "user_id": int(user_id),
            "known": int(user_id) in self.store.user_index,
            "item_ids": item_ids,
            "items": [self._item_payload(item_id) for item_id in item_ids],
            "n": len(item_ids),
        }

    def save_cold_start(self, user_id: int, item_ids: list[int]) -> dict[str, Any]:
        unique: list[int] = []
        for item_id in item_ids:
            value = int(item_id)
            if value not in self.items.index:
                raise KeyError(f"unknown item_id {value}")
            if value not in unique:
                unique.append(value)
        if not unique:
            raise ValueError("cold start needs at least one title")
        if len(unique) > 5:
            raise ValueError("cold start accepts at most 5 titles")
        self.cold_start.put(int(user_id), unique)
        return self.user_cold_start(int(user_id))

    def _seed_query(self, item_ids: list[int]) -> np.ndarray:
        vectors = [self.index.vector_for(item_id) for item_id in item_ids if item_id in self.index.id_to_row]
        if not vectors:
            raise ValueError("cold start titles are missing from the item index")
        query = np.mean(vectors, axis=0).astype(np.float32)
        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm
        return query.astype(np.float32)

    def _seeded_payloads(
        self,
        user_id: int,
        seed_ids: list[int],
        seen: set[int],
        k: int,
        genre: str | None,
        retrieve_width: int,
        year_min: int | None,
        year_max: int | None,
        diversify: bool,
        mmr_lambda: float,
        control: tuple[float, str, dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        blocked = set(seen)
        blocked.update(seed_ids)
        query = self._seed_query(seed_ids)
        retrieved = self.index.search(query, k=retrieve_width, exclude=blocked)
        retrieved = self._filter_pairs(retrieved, genre, year_min, year_max)
        seed_titles = [str(self.items.loc[item_id, "title"]) for item_id in seed_ids if item_id in self.items.index]
        seed_label = ", ".join(seed_titles[:3]) or "the titles you picked"
        candidates: list[dict[str, Any]] = []
        for item_id, score in retrieved:
            match = cosine_to_match_score(score)
            payload = self._item_payload(
                item_id,
                self._explain_fields(
                    item_id,
                    user_id=user_id,
                    lane="retrieval",
                    score=float(score),
                    raw_score=float(score),
                    match_score=match,
                    tower_score=float(score),
                    cold_start=True,
                ),
            )
            payload["why"] = f"Close to {seed_label} in the item-tower space."
            payload["seeded"] = True
            candidates.append(payload)
        ranked = sorted(
            candidates,
            key=lambda item: (-float(item.get("match_score", 0.0)), -float(item.get("popularity", 0.0)), int(item["item_id"])),
        )
        items = ranked[: max(k, len(ranked)) if diversify else k]
        for item in items:
            item["lane"] = "ranking"
        if diversify:
            items = self._diversify_payloads(items, k, mmr_lambda, control)
        else:
            items = items[:k]
        return candidates[: max(k, retrieve_width)], items

    def recommend(
        self,
        user_id: int,
        k: int = SETTINGS.default_k,
        genre: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        retrieve_k: int | None = None,
        diversify: bool = False,
        mmr_lambda: float = 0.7,
        seed_item_ids: list[int] | None = None,
        diversity_strength: float | None = None,
        similarity: str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        k = max(1, min(int(k), 40))
        genre = self.normalize_genre(genre)
        year_min = None if year_min is None else int(year_min)
        year_max = None if year_max is None else int(year_max)
        mmr_lambda = min(1.0, max(0.0, float(mmr_lambda)))
        mode = normalize_similarity(similarity)
        control: tuple[float, str, dict[str, Any]] | None = None
        if diversity_strength is not None or (diversify and similarity is not None):
            strength = 1.0 - mmr_lambda if diversity_strength is None else min(1.0, max(0.0, float(diversity_strength)))
            diversify = True
            mmr_lambda = lambda_for_strength(strength)
            control = (strength, mode, {})
        known = user_id in self.store.user_index
        seen = set(self.seen.get(user_id, set())) if known else set()
        seen.update(self.feedback.blocked_items(user_id))
        seen.update(self._preferred_item_ids(user_id))
        if known:
            self._sync_user_taste(user_id)
        history = self.user_history(user_id) if known else []
        live_feedback = self.user_feedback(user_id)
        pool_size = len(self.store.item_ids)
        requested_retrieve = SETTINGS.retrieve_k if retrieve_k is None else int(retrieve_k)
        requested_retrieve = max(k, min(requested_retrieve, pool_size))
        need_full_pool = bool(genre) or year_min is not None or year_max is not None
        retrieve_width = pool_size if need_full_pool else requested_retrieve
        seeds = [int(item_id) for item_id in (seed_item_ids or self.cold_start.get(int(user_id))) if int(item_id) in self.items.index]
        if seed_item_ids:
            self.save_cold_start(int(user_id), seeds)

        if not known and seeds:
            candidates, items = self._seeded_payloads(
                user_id,
                seeds,
                seen,
                k,
                genre,
                retrieve_width,
                year_min,
                year_max,
                diversify,
                mmr_lambda,
                control,
            )
            baseline = self._popularity_payloads(
                user_id,
                seen | set(seeds),
                k,
                genre,
                cold_start=True,
                year_min=year_min,
                year_max=year_max,
                diversify=diversify,
                mmr_lambda=mmr_lambda,
            )
            seed_titles = [str(self.items.loc[item_id, "title"]) for item_id in seeds]
            message = "New user; seeded recommendations from " + ", ".join(seed_titles) + "."
            if (genre or year_min is not None or year_max is not None) and not items:
                message = "New user; no seeded titles match the requested filters."
            result = {
                "user_id": user_id,
                "k": k,
                "genre": genre or "",
                "year_min": year_min,
                "year_max": year_max,
                "retrieve_k": retrieve_width,
                "diversify": bool(diversify),
                "mmr_lambda": mmr_lambda,
                "diversity": intra_list_diversity([item["genres"] for item in items]),
                "cold_start": True,
                "seeded": True,
                "seed_item_ids": seeds,
                "strategy": "seeded",
                "message": message,
                "history": history,
                "feedback": live_feedback,
                "candidates": candidates[:k] if not need_full_pool else candidates[:requested_retrieve],
                "items": items,
                "baseline": baseline,
            }
        elif not known:
            items = self._popularity_payloads(
                user_id,
                seen,
                k,
                genre,
                cold_start=True,
                year_min=year_min,
                year_max=year_max,
                diversify=diversify,
                mmr_lambda=mmr_lambda,
                control=control,
            )
            message = "Unknown user; falling back to popularity."
            if (genre or year_min is not None or year_max is not None) and not items:
                message = "Unknown user; no popular titles match the requested filters."
            result = {
                "user_id": user_id,
                "k": k,
                "genre": genre or "",
                "year_min": year_min,
                "year_max": year_max,
                "retrieve_k": retrieve_width,
                "diversify": bool(diversify),
                "mmr_lambda": mmr_lambda,
                "diversity": intra_list_diversity([item["genres"] for item in items]),
                "cold_start": True,
                "strategy": "popularity",
                "message": message,
                "history": history,
                "feedback": live_feedback,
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
                k=retrieve_width,
                query=self.user_vector(user_id),
            )
            keep = max(requested_retrieve, k)
            candidates = self._filter_pairs(candidates, genre, year_min, year_max)[:keep]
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
            rank_width = len(candidates) if diversify else k
            if self.ranker is None:
                ranked_pairs = candidates[:rank_width]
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
                    self.ranker, user_id, candidates, self.store, self.popularity, k=rank_width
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
            if diversify:
                items = self._diversify_payloads(items, k, mmr_lambda, control)
            else:
                items = items[:k]
            baseline = self._popularity_payloads(
                user_id,
                seen,
                k,
                genre,
                cold_start=False,
                year_min=year_min,
                year_max=year_max,
                diversify=diversify,
                mmr_lambda=mmr_lambda,
            )
            message = ""
            if (genre or year_min is not None or year_max is not None) and not items:
                message = "No unseen titles match the requested filters."
            result = {
                "user_id": user_id,
                "k": k,
                "genre": genre or "",
                "year_min": year_min,
                "year_max": year_max,
                "retrieve_k": retrieve_width,
                "diversify": bool(diversify),
                "mmr_lambda": mmr_lambda,
                "diversity": intra_list_diversity([item["genres"] for item in items]),
                "cold_start": False,
                "strategy": strategy,
                "message": message,
                "history": history,
                "feedback": live_feedback,
                "candidates": candidate_payload,
                "items": items,
                "baseline": baseline,
            }

        if control is not None:
            result["diversity_strength"] = control[0]
            result["similarity"] = control[1]
            result["diversity_report"] = control[2] or tradeoff_report([], [], self.item_genres, k)

        latency_ms = (time.perf_counter() - started) * 1000.0
        self.latency.add(latency_ms)
        result["latency_ms"] = latency_ms
        self.recommendation_history.record(result)
        return result

    def _excluded_items(self, user_id: int) -> set[int]:
        known = user_id in self.store.user_index
        excluded = set(self.seen.get(user_id, set())) if known else set()
        excluded.update(self.feedback.blocked_items(user_id))
        excluded.update(self._preferred_item_ids(user_id))
        return excluded

    def _score_known_user(
        self,
        user_id: int,
        candidates: list[tuple[int, float]],
        store=None,
    ) -> list[tuple[int, float]]:
        if self.ranker is None:
            return [(int(i), float(s)) for i, s in candidates]
        ranked = rank_candidates(
            self.ranker, user_id, candidates, store or self.store, self.popularity, k=len(candidates)
        )
        return [(item.item_id, item.score) for item in ranked]

    def _scored_pool(
        self,
        user_id: int,
        k: int,
        genre: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        retrieve_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """The relevance-ordered pool behind /recommend, without logging or explanations."""
        excluded = self._excluded_items(user_id)
        size = len(self.store.item_ids)
        width = max(k, min(SETTINGS.retrieve_k if retrieve_k is None else int(retrieve_k), size))
        filtered = bool(genre) or year_min is not None or year_max is not None
        search = size if filtered else width
        if user_id in self.store.user_index:
            hits = self.index.search(self.user_vector(user_id), k=search, exclude=excluded)
            return self._score_known_user(user_id, self._filter_pairs(hits, genre, year_min, year_max)[:width])
        seeds = [i for i in self.cold_start.get(user_id) if i in self.items.index]
        if seeds:
            hits = self.index.search(self._seed_query(seeds), k=search, exclude=excluded | set(seeds))
            hits = self._filter_pairs(hits, genre, year_min, year_max)
            scored = [(i, cosine_to_match_score(s)) for i, s in hits]
            return sorted(scored, key=lambda p: (-p[1], -self._normalized_popularity(p[0]), p[0]))
        hits = self.popularity.recommend(user_id, excluded, k=len(self.popularity.ranked_items))
        hits = self._filter_pairs(hits, genre, year_min, year_max)[: max(k, SETTINGS.retrieve_k)]
        return [(i, self._normalized_popularity(i)) for i, _ in hits]

    def diversity_sweep(
        self,
        user_id: int,
        k: int = SETTINGS.default_k,
        similarity: str | None = None,
        genre: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        retrieve_k: int | None = None,
    ) -> dict[str, Any]:
        k = max(1, min(int(k), 40))
        mode = normalize_similarity(similarity)
        genre = self.normalize_genre(genre)
        pool = self._scored_pool(int(user_id), k, genre, year_min, year_max, retrieve_k)
        sim = self._similarity_fn(mode)
        points = []
        for strength in SWEEP_STRENGTHS:
            chosen = rerank_by_strength(pool, sim, k, strength)
            report = tradeoff_report(pool, chosen, self.item_genres, k)
            points.append(
                {
                    "strength": strength,
                    "mmr_lambda": lambda_for_strength(strength),
                    "diversity": report["diversity_after"],
                    "relevance": report["relevance_after"],
                    "n_genres": report["genres_after"],
                    "n_replaced": report["n_replaced"],
                    "item_ids": chosen,
                }
            )
        return {"user_id": int(user_id), "k": k, "similarity": mode, "pool_size": len(pool), "points": points}

    def beyond_accuracy(self, k: int = SETTINGS.default_k) -> dict[str, Any]:
        k = max(1, min(int(k), 40))
        if k not in self._beyond_accuracy:
            store = replace(self.store, user_genre_matrix=self._base_user_genre_matrix)
            self._beyond_accuracy[k] = evaluate_beyond_accuracy(
                self.tables, self.model, store, self.index, self.ranker, k=k
            )
        return self._beyond_accuracy[k]

    def group_recommend(
        self,
        user_ids: list[int],
        k: int = SETTINGS.default_k,
        aggregation: str | None = None,
        genre: str | None = None,
    ) -> dict[str, Any]:
        members = validate_group(user_ids)
        method = normalize_aggregation(aggregation)
        for user_id in members:
            if user_id not in self.store.user_index:
                raise KeyError(f"unknown user_id {user_id}")
        k = max(1, min(int(k), 40))
        genre = self.normalize_genre(genre)
        excluded: set[int] = set()
        for user_id in members:
            excluded |= self._excluded_items(user_id)
        size = len(self.store.item_ids)
        scores: dict[int, dict[int, float]] = {}
        ranks: dict[int, dict[int, int]] = {}
        for user_id in members:
            hits = self.index.search(self.user_vector(user_id), k=size, exclude=excluded)
            pool = self._score_known_user(user_id, self._filter_pairs(hits, genre))
            scores[user_id] = normalize_member_scores(dict(pool))
            ranks[user_id] = {item_id: pos for pos, (item_id, _) in enumerate(pool, start=1)}
        chosen = group_rank(scores, k, method)
        items = [
            self._item_payload(
                item_id,
                {
                    "score": float(score),
                    "members": [
                        {"user_id": m, "score": scores[m][item_id], "rank": ranks[m][item_id]} for m in members
                    ],
                },
            )
            for item_id, score in chosen
        ]
        summary = []
        for m in members:
            values = [scores[m][i] for i, _ in chosen]
            summary.append(
                {
                    "user_id": m,
                    "preferred_genres": sorted(self._preferred_genres(m)),
                    "satisfaction": float(np.mean(values)) if values else 0.0,
                    "in_personal_top_k": sum(ranks[m][i] <= k for i, _ in chosen),
                }
            )
        n_candidates = len(scores[members[0]])
        return {
            "user_ids": members,
            "k": k,
            "aggregation": method,
            "genre": genre or "",
            "n_excluded": len(excluded),
            "n_candidates": n_candidates,
            "members": summary,
            "min_satisfaction": min(row["satisfaction"] for row in summary),
            "items": items,
            "message": "" if items else "No titles are unseen by every member for this request.",
        }

    def what_if_options(self, user_id: int) -> dict[str, Any]:
        if user_id not in self.store.user_index:
            raise KeyError(f"unknown user_id {user_id}")
        history = self.user_history(user_id, limit=len(self.tables["train"]))
        excluded = self._excluded_items(user_id)
        available = [self._item_payload(i) for i in self.store.item_ids if i not in excluded]
        return {
            "user_id": user_id,
            "max_edits": MAX_EDITS,
            "history": history,
            "available": sorted(available, key=lambda item: item["title"]),
        }

    def what_if(
        self,
        user_id: int,
        add_item_ids: list[int] | None = None,
        remove_item_ids: list[int] | None = None,
        k: int = SETTINGS.default_k,
        influence: float = 0.5,
    ) -> dict[str, Any]:
        user_id = int(user_id)
        if user_id not in self.store.user_index:
            raise KeyError(f"unknown user_id {user_id}")
        k = max(1, min(int(k), 40))
        influence = min(1.0, max(0.0, float(influence)))
        added = list(dict.fromkeys(int(i) for i in add_item_ids or []))
        removed = list(dict.fromkeys(int(i) for i in remove_item_ids or []))
        if len(added) + len(removed) > MAX_EDITS:
            raise ValueError(f"a simulation accepts at most {MAX_EDITS} edits")
        history = set(self.seen.get(user_id, set()))
        for item_id in added + removed:
            if item_id not in self.index.id_to_row:
                raise KeyError(f"unknown item_id {item_id}")
        for item_id in added:
            if item_id in history:
                raise ValueError(f"item_id {item_id} is already in history")
        for item_id in removed:
            if item_id not in history:
                raise ValueError(f"item_id {item_id} is not in history")

        query = self.user_vector(user_id)
        width = max(k, min(SETTINGS.retrieve_k, len(self.store.item_ids)))
        excluded = self._excluded_items(user_id)
        before = self._score_known_user(user_id, self.index.search(query, k=width, exclude=excluded))

        def genres(ids):
            return [self.store.item_genre_matrix[self.store.item_index[i]] for i in ids]

        row = self.store.user_index[user_id]
        base_genres = self.store.user_genre_matrix[row]
        new_genres = shift_genres(base_genres, genres(added), genres(removed), influence)
        matrix = np.array(self.store.user_genre_matrix, copy=True)
        matrix[row] = new_genres
        store = replace(self.store, user_genre_matrix=matrix)
        new_query = shift_query(
            query, encode_user(self.model, self.store, user_id), encode_user(self.model, store, user_id)
        )
        new_excluded = (excluded - set(removed)) | set(added)
        new_excluded |= self.feedback.blocked_items(user_id) | set(self._preferred_item_ids(user_id))
        after = self._score_known_user(
            user_id, self.index.search(new_query, k=width, exclude=new_excluded), store
        )

        before_ids = [i for i, _ in before[:k]]
        after_ids = [i for i, _ in after[:k]]
        diff = compare_lists(before_ids, after_ids)
        old_rank = {i: pos for pos, (i, _) in enumerate(before, start=1)}
        shifts = [
            {"genre": name, "before": float(a), "after": float(b)}
            for name, a, b in zip(self.store.genres, base_genres, new_genres, strict=True)
            if abs(float(a) - float(b)) > 1e-6
        ]
        return {
            "user_id": user_id,
            "k": k,
            "influence": influence,
            "added": [self._item_payload(i) for i in added],
            "removed": [self._item_payload(i) for i in removed],
            "n_history_before": len(history),
            "n_history_after": len(history) + len(added) - len(removed),
            "query_shift": 0.0 if new_query is query else float(max(0.0, 1.0 - np.dot(query, new_query))),
            "genre_shifts": shifts,
            "overlap": diff["overlap"],
            "before": [self._item_payload(i, {"score": s, "rank": r}) for r, (i, s) in enumerate(before[:k], 1)],
            "after": [
                self._item_payload(
                    i,
                    {
                        "score": s,
                        "rank": r,
                        "previous_rank": old_rank.get(i),
                        "move": diff["moves"].get(i),
                        "entered": i in diff["entered"],
                    },
                )
                for r, (i, s) in enumerate(after[:k], 1)
            ],
            "entered": [self._item_payload(i) for i in diff["entered"]],
            "dropped": [self._item_payload(i) for i in diff["dropped"]],
        }

    def compare_titles(self, left_item_id: int, right_item_id: int) -> dict[str, Any]:
        left = self.item_detail(int(left_item_id))
        right = self.item_detail(int(right_item_id))
        left_genres = split_genres(left["genres"])
        right_genres = split_genres(right["genres"])
        shared = sorted(set(left_genres) & set(right_genres))
        return {
            "left": left,
            "right": right,
            "shared_genres": shared,
            "left_only_genres": sorted(set(left_genres) - set(right_genres)),
            "right_only_genres": sorted(set(right_genres) - set(left_genres)),
            "genre_overlap": genre_jaccard(left["genres"], right["genres"]),
            "same_year": int(left["year"]) == int(right["year"]),
            "same_title": int(left_item_id) == int(right_item_id),
        }

    def compare_users(self, left_user_id: int, right_user_id: int, k: int = SETTINGS.default_k) -> dict[str, Any]:
        k = max(1, min(int(k), 40))
        left = self.recommend(user_id=int(left_user_id), k=k)
        right = self.recommend(user_id=int(right_user_id), k=k)
        left_history = {int(item_id) for item_id in self.seen.get(int(left_user_id), set())}
        right_history = {int(item_id) for item_id in self.seen.get(int(right_user_id), set())}
        shared_history_ids = sorted(left_history & right_history)
        left_ids = [int(item["item_id"]) for item in left["items"]]
        right_ids = [int(item["item_id"]) for item in right["items"]]
        shared_ids = [item_id for item_id in left_ids if item_id in set(right_ids)]
        left_genres = self._history_genres(int(left_user_id)) | self._preferred_genres(int(left_user_id))
        right_genres = self._history_genres(int(right_user_id)) | self._preferred_genres(int(right_user_id))
        return {
            "k": k,
            "left": left,
            "right": right,
            "shared_history": [self._item_payload(item_id) for item_id in shared_history_ids if item_id in self.items.index],
            "shared_recommendations": [
                item for item in left["items"] if int(item["item_id"]) in set(shared_ids)
            ],
            "genre_overlap": genre_jaccard(sorted(left_genres), sorted(right_genres)),
            "left_genres": sorted(left_genres),
            "right_genres": sorted(right_genres),
            "same_user": int(left_user_id) == int(right_user_id),
        }

    def recommendation_log(self, user_id: int, limit: int = 8) -> dict[str, Any]:
        return {
            "user_id": int(user_id),
            "recommendations": self.recommendation_history.for_user(user_id, limit=limit),
        }

    def similar(self, item_id: int, k: int = SETTINGS.default_k) -> dict[str, Any]:
        k = max(1, min(int(k), 40))
        item_id = int(item_id)
        if item_id not in self.index.id_to_row or item_id not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        seed = self._item_payload(item_id)
        neighbors = self.index.neighbors(item_id, k=k)
        items = []
        for neighbor_id, score in neighbors:
            match = cosine_to_match_score(score)
            items.append(
                self._item_payload(
                    neighbor_id,
                    {
                        "score": float(score),
                        "raw_score": float(score),
                        "tower_score": float(score),
                        "match_score": match,
                        "match_percent": match_percent(match),
                        "why": why_similar(
                            seed["title"],
                            seed["genres"],
                            str(self.items.loc[neighbor_id, "genres"]),
                            match,
                        ),
                        "lane": "similar",
                    },
                )
            )
        return {"item_id": item_id, "k": k, "seed": seed, "items": items}

    def explain_item(self, user_id: int, item_id: int) -> dict[str, Any]:
        item_id = int(item_id)
        user_id = int(user_id)
        if item_id not in self.items.index:
            raise KeyError(f"unknown item_id {item_id}")
        known = user_id in self.store.user_index
        if known:
            self._sync_user_taste(user_id)
        seen = set(self.seen.get(user_id, set())) if known else set()
        already_seen = item_id in seen
        payload = self.item_detail(item_id)
        tower_score = None
        ranker_score = None
        genre_overlap = None
        candidate_rank = None
        in_candidate_pool = False
        lane = "popularity" if not known else "ranking"
        seeds = [seed_id for seed_id in self.cold_start.get(user_id) if seed_id in self.items.index]
        seeded = (not known) and bool(seeds)
        if (known or seeded) and item_id in self.index.id_to_row:
            query = self.user_vector(user_id) if known else self._seed_query(seeds)
            tower_score = float(np.dot(query, self.index.vector_for(item_id)))
            exclude = seen if not already_seen else seen - {item_id}
            if seeded:
                exclude = set(exclude)
                exclude.update(seeds)
                retrieved = self.index.search(query, k=len(self.store.item_ids), exclude=exclude)
            else:
                retrieved = retrieve_candidates(
                    self.model,
                    self.store,
                    self.index,
                    user_id,
                    exclude,
                    k=len(self.store.item_ids),
                    query=query,
                )
            retrieved_ids = [candidate_id for candidate_id, _ in retrieved]
            if item_id in retrieved_ids:
                in_candidate_pool = True
                candidate_rank = retrieved_ids.index(item_id) + 1
            if known and self.ranker is not None:
                ranked = rank_candidates(
                    self.ranker,
                    user_id,
                    [(item_id, tower_score)],
                    self.store,
                    self.popularity,
                    k=1,
                )
                if ranked:
                    ranker_score = float(ranked[0].score)
                    genre_overlap = float(ranked[0].genre_overlap)
            if seeded:
                lane = "retrieval"
        match = cosine_to_match_score(tower_score) if tower_score is not None else self._normalized_popularity(item_id)
        pop = self._normalized_popularity(item_id)
        retrieval = {
            "in_candidate_pool": in_candidate_pool,
            "candidate_rank": candidate_rank,
            "tower_score": tower_score,
            "match_score": match if tower_score is not None else None,
            "seeded": seeded,
            "seed_item_ids": seeds if seeded else [],
        }
        ranking = {
            "ranker_score": ranker_score,
            "genre_overlap": genre_overlap,
            "popularity": pop,
            "lane": lane,
        }
        payload.update(
            {
                "user_id": user_id,
                "known_user": known,
                "already_seen": already_seen,
                "in_candidate_pool": in_candidate_pool,
                "candidate_rank": candidate_rank,
                "cold_start": not known,
                "seeded": seeded,
                "tower_score": tower_score,
                "ranker_score": ranker_score,
                "genre_overlap": genre_overlap,
                "match_score": match,
                "match_percent": match_percent(match),
                "popularity": pop,
                "retrieval": retrieval,
                "ranking": ranking,
                "why": why_recommended(
                    payload["genres"],
                    self._history_genres(user_id),
                    self._preferred_genres(user_id),
                    tower_match=None if tower_score is None else match,
                    popularity=pop,
                    cold_start=not known and not seeded,
                    lane=lane,
                ),
                "factors": explanation_factors(
                    payload["genres"],
                    self._history_genres(user_id),
                    self._preferred_genres(user_id),
                    tower_match=None if tower_score is None else match,
                    popularity=pop,
                    genre_overlap=genre_overlap,
                    ranker_score=ranker_score,
                    cold_start=not known and not seeded,
                    already_seen=already_seen,
                ),
                "neighbors": [
                    {"item_id": neighbor_id, "score": float(score)}
                    for neighbor_id, score in (
                        self.index.neighbors(item_id, k=3) if item_id in self.index.id_to_row else []
                    )
                ],
            }
        )
        if seeded:
            seed_titles = [str(self.items.loc[seed_id, "title"]) for seed_id in seeds]
            payload["why"] = "Close to " + ", ".join(seed_titles[:3]) + " in the item-tower space."
        return payload

    def metrics(self) -> dict[str, Any]:
        return {
            "latency": self.latency.snapshot(),
            "offline": self.offline_metrics,
            "n_users": len(self.store.user_ids),
            "n_items": len(self.store.item_ids),
            "cache": {
                "hits": self.cache_hits,
                "misses": self.cache_misses,
                "size": len(self._user_vectors),
            },
        }

    def recommend_batch(
        self,
        user_ids: list[int],
        k: int = SETTINGS.default_k,
        genre: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        retrieve_k: int | None = None,
        diversify: bool = False,
        mmr_lambda: float = 0.7,
        diversity_strength: float | None = None,
        similarity: str | None = None,
    ) -> dict[str, Any]:
        if not user_ids:
            raise ValueError("user_ids must contain at least one id")
        if len(user_ids) > 16:
            raise ValueError("batch recommend accepts at most 16 user ids")
        results = [
            self.recommend(
                user_id=int(user_id),
                k=k,
                genre=genre,
                year_min=year_min,
                year_max=year_max,
                retrieve_k=retrieve_k,
                diversify=diversify,
                mmr_lambda=mmr_lambda,
                diversity_strength=diversity_strength,
                similarity=similarity,
            )
            for user_id in user_ids
        ]
        return {"k": k, "n": len(results), "results": results}
