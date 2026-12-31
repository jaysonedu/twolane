from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class RecommendationHistory:
    """Append-only JSONL log of served recommendation lists."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._rows: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            self._rows.append(json.loads(text))

    def record(self, payload: dict[str, Any], *, timestamp: int | None = None) -> dict[str, Any]:
        row = {
            "timestamp": int(timestamp if timestamp is not None else time.time()),
            "user_id": int(payload["user_id"]),
            "k": int(payload.get("k") or 0),
            "genre": str(payload.get("genre") or ""),
            "year_min": payload.get("year_min"),
            "year_max": payload.get("year_max"),
            "strategy": str(payload.get("strategy") or ""),
            "cold_start": bool(payload.get("cold_start")),
            "item_ids": [int(item["item_id"]) for item in payload.get("items") or []],
            "titles": [str(item.get("title") or "") for item in payload.get("items") or []],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        self._rows.append(row)
        return row

    def for_user(self, user_id: int, limit: int = 8) -> list[dict[str, Any]]:
        rows = [row for row in self._rows if int(row["user_id"]) == int(user_id)]
        rows.sort(key=lambda row: int(row["timestamp"]), reverse=True)
        return rows[: max(1, int(limit))]
