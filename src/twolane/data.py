from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from twolane.paths import SAMPLE_DIR


@dataclass
class Dataset:
    users: pd.DataFrame
    items: pd.DataFrame
    interactions: pd.DataFrame
    source: str

    @property
    def n_users(self) -> int:
        return int(self.users["user_id"].nunique())

    @property
    def n_items(self) -> int:
        return int(self.items["item_id"].nunique())


def load_sample(sample_dir: Path | None = None) -> Dataset:
    root = sample_dir or SAMPLE_DIR
    users = pd.read_csv(root / "users.csv")
    items = pd.read_csv(root / "items.csv")
    interactions = pd.read_csv(root / "interactions.csv")
    _validate(users, items, interactions)
    interactions = interactions.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)
    return Dataset(users=users, items=items, interactions=interactions, source=str(root))


def load_movielens(raw_dir: Path) -> Dataset:
    ratings_path = raw_dir / "u.data"
    items_path = raw_dir / "u.item"
    users_path = raw_dir / "u.user"
    if not ratings_path.exists():
        raise FileNotFoundError(
            f"MovieLens files not found in {raw_dir}. Run scripts/download_movielens.py first."
        )

    interactions = pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
    )
    interactions["click"] = (interactions["rating"] >= 4).astype(int)

    genre_names = [
        "unknown",
        "Action",
        "Adventure",
        "Animation",
        "Children",
        "Comedy",
        "Crime",
        "Documentary",
        "Drama",
        "Fantasy",
        "Film-Noir",
        "Horror",
        "Musical",
        "Mystery",
        "Romance",
        "Sci-Fi",
        "Thriller",
        "War",
        "Western",
    ]
    raw_items = pd.read_csv(
        items_path,
        sep="|",
        encoding="latin-1",
        header=None,
        engine="python",
    )
    items = pd.DataFrame(
        {
            "item_id": raw_items[0].astype(int),
            "title": raw_items[1].astype(str),
            "year": raw_items[2].astype(str).str[-4:].replace("", "0"),
        }
    )
    genre_flags = raw_items.iloc[:, 5:24]
    genres = []
    for row in genre_flags.itertuples(index=False):
        labels = [genre_names[i] for i, flag in enumerate(row) if int(flag) == 1 and genre_names[i] != "unknown"]
        genres.append("|".join(labels) if labels else "unknown")
    items["genres"] = genres
    items["year"] = pd.to_numeric(items["year"], errors="coerce").fillna(0).astype(int)

    raw_users = pd.read_csv(
        users_path,
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip"],
        engine="python",
    )
    users = pd.DataFrame(
        {
            "user_id": raw_users["user_id"].astype(int),
            "age_bucket": raw_users["age"].astype(int).map(_age_bucket),
            "preferred_genres": "",
        }
    )
    _validate(users, items, interactions)
    interactions = interactions.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)
    return Dataset(users=users, items=items, interactions=interactions, source=str(raw_dir))


def load_dataset(source: str = "sample", sample_dir: Path | None = None, raw_dir: Path | None = None) -> Dataset:
    if source == "sample":
        return load_sample(sample_dir)
    if source == "movielens":
        from twolane.paths import RAW_DIR

        return load_movielens(raw_dir or (RAW_DIR / "ml-100k"))
    raise ValueError(f"unknown dataset source: {source}")


def _age_bucket(age: int) -> str:
    if age < 25:
        return "18-24"
    if age < 35:
        return "25-34"
    if age < 45:
        return "35-44"
    if age < 55:
        return "45-54"
    return "55+"


def _validate(users: pd.DataFrame, items: pd.DataFrame, interactions: pd.DataFrame) -> None:
    required_users = {"user_id", "age_bucket", "preferred_genres"}
    required_items = {"item_id", "title", "genres", "year"}
    required_interactions = {"user_id", "item_id", "rating", "click", "timestamp"}
    if not required_users.issubset(users.columns):
        raise ValueError(f"users.csv missing columns: {required_users - set(users.columns)}")
    if not required_items.issubset(items.columns):
        raise ValueError(f"items.csv missing columns: {required_items - set(items.columns)}")
    if not required_interactions.issubset(interactions.columns):
        raise ValueError(
            f"interactions.csv missing columns: {required_interactions - set(interactions.columns)}"
        )
    if interactions.empty:
        raise ValueError("interactions table is empty")
    if users["user_id"].duplicated().any():
        raise ValueError("users table has duplicate user_id values")
    if items["item_id"].duplicated().any():
        raise ValueError("items table has duplicate item_id values")
    titles = items["title"].astype(str).str.strip()
    if (titles == "").any():
        raise ValueError("items table has empty titles")
    unknown_users = set(interactions["user_id"].astype(int)) - set(users["user_id"].astype(int))
    if unknown_users:
        raise ValueError(f"interactions reference unknown user_id values: {sorted(unknown_users)[:5]}")
    unknown_items = set(interactions["item_id"].astype(int)) - set(items["item_id"].astype(int))
    if unknown_items:
        raise ValueError(f"interactions reference unknown item_id values: {sorted(unknown_items)[:5]}")
