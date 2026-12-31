"""Generate the bundled synthetic interactions dataset.

The catalog is original (not MovieLens titles). User tastes are genre-driven
with popularity bias and timestamp order so a time split is meaningful.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample"

GENRES = [
    "Drama",
    "Comedy",
    "Thriller",
    "Sci-Fi",
    "Romance",
    "Action",
    "Documentary",
    "Animation",
    "Horror",
    "Mystery",
]

TITLES = [
    ("Night Shift Radio", "Drama"),
    ("Copper Harbor", "Drama"),
    ("The Last Cartographer", "Drama"),
    ("Paper Lanterns", "Drama"),
    ("Second Shift Choir", "Drama"),
    ("Open Mic Almanac", "Comedy"),
    ("Roommates for Hire", "Comedy"),
    ("The Backup Plan B", "Comedy"),
    ("Parking Lot Opera", "Comedy"),
    ("Uncle of the Year", "Comedy"),
    ("Glass Corridor", "Thriller"),
    ("Afterimage Protocol", "Thriller"),
    ("Nine Minutes Late", "Thriller"),
    ("The Quiet Floor", "Thriller"),
    ("Witness Pattern", "Thriller"),
    ("Orbital Orchard", "Sci-Fi"),
    ("Signal From Keel", "Sci-Fi"),
    ("Memory Tax", "Sci-Fi"),
    ("The Glass Moon", "Sci-Fi"),
    ("Low Orbit Diner", "Sci-Fi"),
    ("Letters to June", "Romance"),
    ("Harbor Lights Twice", "Romance"),
    ("Borrowed Summer", "Romance"),
    ("The Slow Reply", "Romance"),
    ("Platform Nine Coffee", "Romance"),
    ("Redline Courier", "Action"),
    ("North Bridge Run", "Action"),
    ("Steel Orchard", "Action"),
    ("Night Freight", "Action"),
    ("Canyon Relay", "Action"),
    ("Salt and Census", "Documentary"),
    ("The Repair Index", "Documentary"),
    ("River Census", "Documentary"),
    ("Night Kitchen Notes", "Documentary"),
    ("Maps of Work", "Documentary"),
    ("Kite Season", "Animation"),
    ("The Paper Fox", "Animation"),
    ("Lantern District", "Animation"),
    ("Cloud Bakery", "Animation"),
    ("Tiny Orchestra", "Animation"),
    ("Attic Frequency", "Horror"),
    ("The Spare Key", "Horror"),
    ("House with Extra Stairs", "Horror"),
    ("Low Tide Motel", "Horror"),
    ("Static Parish", "Horror"),
    ("The Missing Index", "Mystery"),
    ("Blue Envelope", "Mystery"),
    ("Closed Stacks", "Mystery"),
    ("Sunday Cipher", "Mystery"),
    ("The Other Tenant", "Mystery"),
    ("Winter Circuit", "Drama"),
    ("Joke With No Punchline", "Comedy"),
    ("Dead Drop Picnic", "Thriller"),
    ("Asteroid Library", "Sci-Fi"),
    ("Two Tickets Home", "Romance"),
    ("Dust Devil Rally", "Action"),
    ("Hands That Build", "Documentary"),
    ("Moon Mail", "Animation"),
    ("The Humming Wall", "Horror"),
    ("Alibi Weather", "Mystery"),
    ("Crosswind Letters", "Drama"),
    ("Standby Passenger", "Comedy"),
    ("Cold Open Case", "Thriller"),
    ("Garden of Relays", "Sci-Fi"),
]

AGE_BUCKETS = ["18-24", "25-34", "35-44", "45-54", "55+"]
START_TS = 1_704_067_200  # 2024-01-01 UTC


def _item_rows() -> list[dict[str, str | int]]:
    rows = []
    for idx, (title, primary) in enumerate(TITLES, start=1):
        secondary = GENRES[(idx * 3) % len(GENRES)]
        genres = primary if secondary == primary else f"{primary}|{secondary}"
        rows.append(
            {
                "item_id": idx,
                "title": title,
                "genres": genres,
                "year": 2014 + (idx % 12),
            }
        )
    return rows


def _user_rows(rng: np.random.Generator, n_users: int) -> list[dict[str, str | int]]:
    rows = []
    for user_id in range(1, n_users + 1):
        prefs = rng.choice(GENRES, size=2, replace=False)
        rows.append(
            {
                "user_id": user_id,
                "age_bucket": AGE_BUCKETS[int(rng.integers(0, len(AGE_BUCKETS)))],
                "preferred_genres": "|".join(prefs.tolist()),
            }
        )
    return rows


def _genre_set(value: str) -> set[str]:
    return {part for part in value.split("|") if part}


def generate(n_users: int = 120, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    items = _item_rows()
    users = _user_rows(rng, n_users)
    item_genres = {int(row["item_id"]): _genre_set(str(row["genres"])) for row in items}
    popularity = rng.dirichlet(np.ones(len(items)) * 0.7)

    interactions: list[dict[str, int | float]] = []
    clock = START_TS
    for user in users:
        user_id = int(user["user_id"])
        prefs = _genre_set(str(user["preferred_genres"]))
        n_events = int(rng.integers(8, 28))
        scores = []
        for item in items:
            item_id = int(item["item_id"])
            overlap = len(prefs & item_genres[item_id])
            score = 0.15 + 0.55 * overlap + 1.4 * popularity[item_id - 1]
            scores.append(score)
        probs = np.array(scores, dtype=np.float64)
        probs = probs / probs.sum()
        chosen = rng.choice(len(items), size=n_events, replace=False, p=probs)
        for offset, item_idx in enumerate(chosen):
            item_id = int(items[int(item_idx)]["item_id"])
            overlap = len(prefs & item_genres[item_id])
            rating = float(np.clip(rng.normal(2.6 + 0.7 * overlap, 0.7), 1.0, 5.0))
            click = int(rating >= 3.0 or rng.random() < 0.35)
            clock += int(rng.integers(3_600, 86_400))
            interactions.append(
                {
                    "user_id": user_id,
                    "item_id": item_id,
                    "rating": round(rating, 2),
                    "click": click,
                    "timestamp": clock + offset,
                }
            )

    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / "users.csv", users, ["user_id", "age_bucket", "preferred_genres"])
    _write_csv(OUT / "items.csv", items, ["item_id", "title", "genres", "year"])
    _write_csv(
        OUT / "interactions.csv",
        interactions,
        ["user_id", "item_id", "rating", "click", "timestamp"],
    )
    print(f"wrote {len(users)} users, {len(items)} items, {len(interactions)} interactions")


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    generate()
