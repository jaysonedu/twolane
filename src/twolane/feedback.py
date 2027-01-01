from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

ALLOWED_EVENTS = ("like", "dislike", "hide", "click", "restore")
BLOCKING_EVENTS = {"dislike", "hide"}


class FeedbackStore:
    """Append-only JSONL log of live user events."""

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

    def record(
        self,
        user_id: int,
        item_id: int,
        event: str,
        *,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        name = str(event).strip().lower()
        if name not in ALLOWED_EVENTS:
            raise ValueError(f"unknown feedback event {event!r}; expected one of {ALLOWED_EVENTS}")
        payload = {
            "user_id": int(user_id),
            "item_id": int(item_id),
            "event": name,
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
        self._events.append(payload)
        return payload

    def for_user(self, user_id: int, limit: int = 50) -> list[dict[str, Any]]:
        rows = [event for event in self._events if int(event["user_id"]) == int(user_id)]
        rows.sort(key=lambda event: (int(event["timestamp"]), int(event["item_id"])), reverse=True)
        return rows[: max(1, int(limit))]

    def blocked_items(self, user_id: int) -> set[int]:
        latest: dict[int, str] = {}
        for event in self._events:
            if int(event["user_id"]) != int(user_id):
                continue
            latest[int(event["item_id"])] = str(event["event"])
        return {item_id for item_id, name in latest.items() if name in BLOCKING_EVENTS}

    def liked_items(self, user_id: int) -> set[int]:
        latest: dict[int, str] = {}
        for event in self._events:
            if int(event["user_id"]) != int(user_id):
                continue
            latest[int(event["item_id"])] = str(event["event"])
        return {item_id for item_id, name in latest.items() if name == "like"}

    def hidden_events(self, user_id: int) -> list[dict[str, Any]]:
        latest: dict[int, dict[str, Any]] = {}
        for event in self._events:
            if int(event["user_id"]) != int(user_id):
                continue
            latest[int(event["item_id"])] = event
        hidden = [event for event in latest.values() if str(event.get("event")) == "hide"]
        hidden.sort(key=lambda event: (int(event["timestamp"]), int(event["item_id"])), reverse=True)
        return hidden
