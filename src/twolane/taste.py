from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class TasteStore:
    """JSON map of edited genre and title preferences."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._rows: dict[int, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        for key, row in payload.items():
            self._rows[int(key)] = {
                "user_id": int(row["user_id"]),
                "preferred_genres": [str(name) for name in row.get("preferred_genres") or []],
                "preferred_item_ids": [int(item_id) for item_id in row.get("preferred_item_ids") or []],
                "timestamp": int(row.get("timestamp") or 0),
            }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {str(user_id): row for user_id, row in sorted(self._rows.items())}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def get(self, user_id: int) -> dict[str, Any] | None:
        row = self._rows.get(int(user_id))
        if row is None:
            return None
        return {
            "user_id": int(row["user_id"]),
            "preferred_genres": list(row["preferred_genres"]),
            "preferred_item_ids": list(row["preferred_item_ids"]),
            "timestamp": int(row["timestamp"]),
        }

    def put(
        self,
        user_id: int,
        preferred_genres: list[str],
        preferred_item_ids: list[int],
        *,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        genres: list[str] = []
        for name in preferred_genres:
            text = str(name).strip()
            if text and text not in genres:
                genres.append(text)
        item_ids: list[int] = []
        for item_id in preferred_item_ids:
            value = int(item_id)
            if value not in item_ids:
                item_ids.append(value)
        row = {
            "user_id": int(user_id),
            "preferred_genres": genres,
            "preferred_item_ids": item_ids,
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        self._rows[int(user_id)] = row
        self._save()
        return self.get(user_id) or row

    def all_user_ids(self) -> list[int]:
        return sorted(self._rows)
