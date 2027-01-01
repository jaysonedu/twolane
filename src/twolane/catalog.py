from __future__ import annotations

from typing import Any

import pandas as pd

from twolane.features import split_genres
from twolane.popularity import PopularityBaseline


def catalog_stats(
    users: pd.DataFrame,
    items: pd.DataFrame,
    interactions: pd.DataFrame,
) -> dict[str, Any]:
    genre_counts: dict[str, int] = {}
    for value in items["genres"].tolist():
        for genre in split_genres(value):
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
    n_users = int(users["user_id"].nunique())
    n_items = int(items["item_id"].nunique())
    n_interactions = int(len(interactions))
    possible = max(n_users * n_items, 1)
    years = items["year"].astype(int)
    ratings = interactions["rating"].astype(float) if "rating" in interactions.columns else None
    return {
        "n_users": n_users,
        "n_items": n_items,
        "n_interactions": n_interactions,
        "n_genres": len(genre_counts),
        "genre_counts": dict(sorted(genre_counts.items())),
        "year_min": int(years.min()) if len(years) else 0,
        "year_max": int(years.max()) if len(years) else 0,
        "sparsity": 1.0 - (n_interactions / possible),
        "mean_rating": float(ratings.mean()) if ratings is not None and len(ratings) else 0.0,
        "mean_interactions_per_user": n_interactions / max(n_users, 1),
    }


def genre_browse(items: pd.DataFrame) -> dict[str, Any]:
    frame = items.copy()
    if "item_id" not in frame.columns:
        frame = frame.reset_index()
    counts: dict[str, int] = {}
    for value in frame["genres"].tolist():
        for genre in split_genres(value):
            counts[genre] = counts.get(genre, 0) + 1
    genres = [
        {"genre": name, "n_titles": counts[name]}
        for name in sorted(counts)
    ]
    return {"n_genres": len(genres), "genres": genres}


def year_browse(items: pd.DataFrame) -> dict[str, Any]:
    frame = items.copy()
    if "item_id" not in frame.columns:
        frame = frame.reset_index()
    counts: dict[int, int] = {}
    for value in frame["year"].tolist():
        year = int(value)
        counts[year] = counts.get(year, 0) + 1
    years = [
        {"year": year, "n_titles": counts[year]}
        for year in sorted(counts, reverse=True)
    ]
    return {"n_years": len(years), "years": years}


CATALOG_SORTS = ("title", "year", "genre")


def normalize_catalog_sort(sort: str | None) -> str:
    text = (sort or "").strip().lower()
    if not text or text in {"default", "match"}:
        return ""
    if text not in CATALOG_SORTS:
        raise ValueError("sort must be title, year, or genre")
    return text


def search_catalog(
    items: pd.DataFrame,
    *,
    query: str | None = None,
    genre: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    limit: int = 20,
    offset: int = 0,
    sort: str | None = None,
) -> dict[str, Any]:
    frame = items.copy()
    if "item_id" not in frame.columns:
        frame = frame.reset_index()

    query_text = (query or "").strip().lower()
    genre_text = (genre or "").strip()
    if genre_text.lower() in {"", "all"}:
        genre_text = ""

    if query_text:
        titles = frame["title"].astype(str).str.lower()
        frame = frame.loc[titles.str.contains(query_text, regex=False)].copy()
        matched = frame["title"].astype(str).str.lower()
        frame["_prefix"] = matched.str.startswith(query_text).astype(int)
        frame["_pos"] = matched.str.find(query_text)
    if genre_text:
        wanted = genre_text.lower()
        mask = frame["genres"].map(
            lambda value: wanted in {name.lower() for name in split_genres(value)}
        )
        frame = frame.loc[mask]
    if year_min is not None:
        frame = frame.loc[frame["year"].astype(int) >= int(year_min)]
    if year_max is not None:
        frame = frame.loc[frame["year"].astype(int) <= int(year_max)]

    sort_key = normalize_catalog_sort(sort)
    if sort_key == "title":
        frame = frame.assign(_title=frame["title"].astype(str).str.lower())
        frame = frame.sort_values(["_title", "item_id"], ascending=[True, True])
    elif sort_key == "year":
        frame = frame.sort_values(["year", "item_id"], ascending=[False, True])
    elif sort_key == "genre":
        frame = frame.assign(
            _genre=frame["genres"].map(
                lambda value: (split_genres(value)[0] if split_genres(value) else "").lower()
            ),
            _title=frame["title"].astype(str).str.lower(),
        )
        frame = frame.sort_values(["_genre", "_title", "item_id"], ascending=[True, True, True])
    elif query_text:
        frame = frame.sort_values(
            ["_prefix", "_pos", "year", "item_id"],
            ascending=[False, True, False, True],
        )
    else:
        frame = frame.sort_values(["year", "item_id"], ascending=[False, True])
    total = int(len(frame))
    start = max(0, int(offset))
    size = max(1, min(int(limit), 50))
    page = frame.iloc[start : start + size]
    rows = []
    for row in page.itertuples(index=False):
        rows.append(
            {
                "item_id": int(row.item_id),
                "title": str(row.title),
                "genres": str(row.genres),
                "year": int(row.year),
            }
        )
    return {
        "query": query or "",
        "genre": genre_text,
        "year_min": year_min,
        "year_max": year_max,
        "sort": sort_key,
        "offset": start,
        "limit": size,
        "total": total,
        "items": rows,
    }


def item_record(
    items: pd.DataFrame,
    item_id: int,
    *,
    popularity: PopularityBaseline | None = None,
    train: pd.DataFrame | None = None,
) -> dict[str, Any]:
    lookup = items if items.index.name == "item_id" else items.set_index("item_id")
    if int(item_id) not in lookup.index:
        raise KeyError(f"unknown item_id {item_id}")
    row = lookup.loc[int(item_id)]
    payload: dict[str, Any] = {
        "item_id": int(item_id),
        "title": str(row["title"]),
        "genres": str(row["genres"]),
        "year": int(row["year"]),
    }
    if popularity is not None:
        payload["popularity"] = float(popularity.scores.get(int(item_id), 0.0))
    if train is not None:
        seen = train.loc[train["item_id"] == int(item_id)]
        payload["n_train_interactions"] = int(len(seen))
        payload["mean_rating"] = float(seen["rating"].mean()) if len(seen) and "rating" in seen.columns else 0.0
    return payload
