from __future__ import annotations

import csv
import io
import json
from typing import Any


EXPORT_FORMATS = ("json", "csv")


def normalize_export_format(value: str | None) -> str:
    name = (value or "json").strip().lower()
    if name not in EXPORT_FORMATS:
        raise ValueError(f"unknown export format {value!r}; expected json or csv")
    return name


def recommendation_csv(payload: dict[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["rank", "item_id", "title", "year", "genres", "match_percent", "why"])
    for index, item in enumerate(payload.get("items") or [], start=1):
        writer.writerow(
            [
                index,
                item.get("item_id", ""),
                item.get("title", ""),
                item.get("year", ""),
                item.get("genres", ""),
                item.get("match_percent", ""),
                item.get("why", ""),
            ]
        )
    return buffer.getvalue()


def recommendation_json(payload: dict[str, Any]) -> str:
    export = {
        "user_id": payload.get("user_id"),
        "k": payload.get("k"),
        "genre": payload.get("genre") or "",
        "strategy": payload.get("strategy"),
        "cold_start": payload.get("cold_start"),
        "items": [
            {
                "rank": index,
                "item_id": item.get("item_id"),
                "title": item.get("title"),
                "year": item.get("year"),
                "genres": item.get("genres"),
                "match_percent": item.get("match_percent"),
                "why": item.get("why"),
            }
            for index, item in enumerate(payload.get("items") or [], start=1)
        ],
    }
    return json.dumps(export, indent=2) + "\n"
