from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

NOTE_LIMIT = 180


def normalize_note(note: str) -> str:
    text = " ".join(str(note).split())
    if not text:
        raise ValueError("note text is required")
    if len(text) > NOTE_LIMIT:
        raise ValueError(f"note must be at most {NOTE_LIMIT} characters")
    return text


class TitleNoteStore:
    """JSON map of short notes keyed by user and item."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._rows: dict[tuple[int, int], dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        for row in payload.get("notes") or []:
            user_id = int(row["user_id"])
            item_id = int(row["item_id"])
            self._rows[(user_id, item_id)] = {
                "user_id": user_id,
                "item_id": item_id,
                "note": str(row["note"]),
                "timestamp": int(row.get("timestamp") or 0),
            }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        notes = [self._rows[key] for key in sorted(self._rows)]
        self.path.write_text(json.dumps({"notes": notes}, indent=2) + "\n", encoding="utf-8")

    def get(self, user_id: int, item_id: int) -> dict[str, Any] | None:
        row = self._rows.get((int(user_id), int(item_id)))
        if row is None:
            return None
        return dict(row)

    def put(
        self,
        user_id: int,
        item_id: int,
        note: str,
        *,
        timestamp: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "user_id": int(user_id),
            "item_id": int(item_id),
            "note": normalize_note(note),
            "timestamp": int(timestamp if timestamp is not None else time.time()),
        }
        self._rows[(int(user_id), int(item_id))] = payload
        self._save()
        return dict(payload)

    def delete(self, user_id: int, item_id: int) -> bool:
        key = (int(user_id), int(item_id))
        if key not in self._rows:
            return False
        del self._rows[key]
        self._save()
        return True

    def for_user(self, user_id: int) -> list[dict[str, Any]]:
        rows = [dict(row) for row in self._rows.values() if int(row["user_id"]) == int(user_id)]
        rows.sort(key=lambda row: (int(row["timestamp"]), int(row["item_id"])), reverse=True)
        return rows
