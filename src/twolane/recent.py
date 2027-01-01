from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

RECENT_LIMIT = 12


class RecentlyViewedStore:
    """JSON log of titles a user opened, newest first."""

    def __init__(self, path: Path, *, limit: int = RECENT_LIMIT) -> None:
        self.path = path
        self.limit = max(1, int(limit))
        self._rows: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        for row in payload.get("views") or []:
            self._rows.append(
                {
                    "user_id": int(row["user_id"]),
                    "item_id": int(row["item_id"]),
                    "timestamp": int(row.get("timestamp") or 0),
                }
            )

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"views": self._rows}, indent=2) + "\n", encoding="utf-8")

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

    def record(
        self,
        user_id: int,
        item_id: int,
        *,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "user_id": int(user_id),
            "item_id": int(item_id),
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        self._rows = [
            row
            for row in self._rows
            if not (int(row["user_id"]) == payload["user_id"] and int(row["item_id"]) == payload["item_id"])
        ]
        self._rows.append(payload)
        self._trim_user(payload["user_id"])
        self._save()
        return dict(payload)

    def for_user(self, user_id: int) -> list[dict[str, Any]]:
        rows = [dict(row) for row in self._rows if int(row["user_id"]) == int(user_id)]
        rows.reverse()
        return rows[: self.limit]
