from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class WatchlistStore:
    """Append-only JSONL log of watchlist adds and removes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._events: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            self._events.append(json.loads(text))

    def _append(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
        self._events.append(payload)
        return payload

    def add(
        self,
        user_id: int,
        item_id: int,
        *,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "user_id": int(user_id),
            "item_id": int(item_id),
            "action": "add",
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        if int(item_id) in self.item_ids(user_id):
            return payload
        return self._append(payload)

    def remove(
        self,
        user_id: int,
        item_id: int,
        *,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "user_id": int(user_id),
            "item_id": int(item_id),
            "action": "remove",
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        if int(item_id) not in self.item_ids(user_id):
            return payload
        return self._append(payload)

    def item_ids(self, user_id: int) -> list[int]:
        latest: dict[int, dict[str, Any]] = {}
        for event in self._events:
            if int(event["user_id"]) != int(user_id):
                continue
            latest[int(event["item_id"])] = event
        saved = [event for event in latest.values() if str(event.get("action")) == "add"]
        saved.sort(key=lambda event: (int(event["timestamp"]), int(event["item_id"])), reverse=True)
        return [int(event["item_id"]) for event in saved]

    def contains(self, user_id: int, item_id: int) -> bool:
        return int(item_id) in set(self.item_ids(user_id))
