from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

QUEUE_LIMIT = 8


class RecommendationQueueStore:
    """JSON map of a short recommendation queue and the current position."""

    def __init__(self, path: Path, *, limit: int = QUEUE_LIMIT) -> None:
        self.path = path
        self.limit = max(1, int(limit))
        self._rows: dict[int, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        for key, row in payload.items():
            item_ids = [int(item_id) for item_id in row.get("item_ids") or []][: self.limit]
            index = int(row.get("index") or 0)
            if item_ids:
                index = max(0, min(index, len(item_ids) - 1))
            else:
                index = 0
            self._rows[int(key)] = {
                "user_id": int(row["user_id"]),
                "item_ids": item_ids,
                "index": index,
                "k": int(row.get("k") or len(item_ids) or 0),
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
            "item_ids": list(row["item_ids"]),
            "index": int(row["index"]),
            "k": int(row["k"]),
            "timestamp": int(row["timestamp"]),
        }

    def put(
        self,
        user_id: int,
        item_ids: list[int],
        *,
        k: int,
        index: int = 0,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        ids: list[int] = []
        for item_id in item_ids:
            value = int(item_id)
            if value not in ids:
                ids.append(value)
            if len(ids) >= self.limit:
                break
        position = 0 if not ids else max(0, min(int(index), len(ids) - 1))
        row = {
            "user_id": int(user_id),
            "item_ids": ids,
            "index": position,
            "k": int(k),
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        self._rows[int(user_id)] = row
        self._save()
        return self.get(int(user_id)) or row

    def step(self, user_id: int, delta: int) -> dict[str, Any]:
        row = self.get(int(user_id))
        if row is None or not row["item_ids"]:
            raise KeyError(f"no recommendation queue for user {user_id}")
        index = max(0, min(int(row["index"]) + int(delta), len(row["item_ids"]) - 1))
        return self.put(
            int(user_id),
            row["item_ids"],
            k=int(row["k"]),
            index=index,
        )
