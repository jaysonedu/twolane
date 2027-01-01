from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class ColdStartStore:
    """JSON map of titles a new user picked before the first seeded list."""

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
                "item_ids": [int(item_id) for item_id in row.get("item_ids") or []],
                "timestamp": int(row.get("timestamp") or 0),
            }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {str(user_id): row for user_id, row in sorted(self._rows.items())}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def get(self, user_id: int) -> list[int]:
        row = self._rows.get(int(user_id))
        if row is None:
            return []
        return list(row["item_ids"])

    def put(
        self,
        user_id: int,
        item_ids: list[int],
        *,
        timestamp: int | None = None,
    ) -> list[int]:
        unique: list[int] = []
        for item_id in item_ids:
            value = int(item_id)
            if value not in unique:
                unique.append(value)
        self._rows[int(user_id)] = {
            "user_id": int(user_id),
            "item_ids": unique,
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        self._save()
        return list(unique)
