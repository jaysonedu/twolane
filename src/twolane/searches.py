from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from twolane.catalog import normalize_catalog_sort

SEARCH_LIMIT = 12
QUERY_LIMIT = 80


def normalize_saved_query(query: str | None) -> str:
    text = " ".join(str(query or "").split())
    if len(text) > QUERY_LIMIT:
        raise ValueError(f"saved search query must be at most {QUERY_LIMIT} characters")
    return text


def normalize_saved_genre(genre: str | None) -> str:
    text = " ".join(str(genre or "").split())
    if text.lower() in {"", "all"}:
        return ""
    return text


class SavedSearchStore:
    """JSON list of catalog searches a user can run again."""

    def __init__(self, path: Path, *, limit: int = SEARCH_LIMIT) -> None:
        self.path = path
        self.limit = max(1, int(limit))
        self._rows: list[dict[str, Any]] = []
        self._next_id = 1
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        self._next_id = int(payload.get("next_id") or 1)
        for row in payload.get("searches") or []:
            self._rows.append(
                {
                    "search_id": int(row["search_id"]),
                    "user_id": int(row["user_id"]),
                    "query": str(row.get("query") or ""),
                    "genre": str(row.get("genre") or ""),
                    "sort": str(row.get("sort") or ""),
                    "timestamp": int(row.get("timestamp") or 0),
                }
            )
            self._next_id = max(self._next_id, int(row["search_id"]) + 1)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"next_id": self._next_id, "searches": self._rows}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _trim_user(self, user_id: int) -> None:
        kept_user = 0
        kept: list[dict[str, Any]] = []
        for row in reversed(self._rows):
            if int(row["user_id"]) != int(user_id):
                kept.append(row)
                continue
            if kept_user >= self.limit:
                continue
            kept.append(row)
            kept_user += 1
        kept.reverse()
        self._rows = kept

    def save(
        self,
        user_id: int,
        *,
        query: str | None = None,
        genre: str | None = None,
        sort: str | None = None,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "search_id": self._next_id,
            "user_id": int(user_id),
            "query": normalize_saved_query(query),
            "genre": normalize_saved_genre(genre),
            "sort": normalize_catalog_sort(sort),
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        if not payload["query"] and not payload["genre"]:
            raise ValueError("saved search needs a query or genre")
        self._rows = [
            row
            for row in self._rows
            if not (
                int(row["user_id"]) == payload["user_id"]
                and str(row["query"]) == payload["query"]
                and str(row["genre"]) == payload["genre"]
                and str(row["sort"]) == payload["sort"]
            )
        ]
        self._next_id += 1
        self._rows.append(payload)
        self._trim_user(payload["user_id"])
        self._save()
        return dict(payload)

    def get(self, user_id: int, search_id: int) -> dict[str, Any] | None:
        for row in self._rows:
            if int(row["user_id"]) == int(user_id) and int(row["search_id"]) == int(search_id):
                return dict(row)
        return None

    def delete(self, user_id: int, search_id: int) -> bool:
        before = len(self._rows)
        self._rows = [
            row
            for row in self._rows
            if not (int(row["user_id"]) == int(user_id) and int(row["search_id"]) == int(search_id))
        ]
        if len(self._rows) == before:
            return False
        self._save()
        return True

    def for_user(self, user_id: int) -> list[dict[str, Any]]:
        rows = [dict(row) for row in self._rows if int(row["user_id"]) == int(user_id)]
        rows.reverse()
        return rows[: self.limit]
