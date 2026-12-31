from __future__ import annotations

from twolane.features import split_genres


def cosine_to_match_score(cosine: float) -> float:
    """Map a cosine similarity in [-1, 1] onto a display score in [0, 1]."""
    value = float(cosine)
    if value != value:
        return 0.0
    clipped = max(-1.0, min(1.0, value))
    return (clipped + 1.0) / 2.0


def unit_interval(value: float) -> float:
    number = float(value)
    if number != number:
        return 0.0
    return max(0.0, min(1.0, number))


def match_percent(match_score: float) -> int:
    return int(round(unit_interval(match_score) * 100.0))


def join_genres(genres: list[str]) -> str:
    names = [genre for genre in genres if genre]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def why_recommended(
    item_genres: str | list[str],
    history_genres: set[str],
    preferred_genres: set[str] | None = None,
    *,
    tower_match: float | None = None,
    popularity: float | None = None,
    cold_start: bool = False,
    lane: str = "ranking",
) -> str:
    genres = item_genres if isinstance(item_genres, list) else split_genres(item_genres)
    preferred = preferred_genres or set()
    if cold_start:
        if popularity is not None and popularity >= 0.4:
            return "Shown as a catalog favorite while this visitor has no train history yet."
        return "Shown from the popularity list because this visitor has no train history yet."

    shared_history = [genre for genre in genres if genre in history_genres]
    shared_pref = [genre for genre in genres if genre in preferred and genre not in history_genres]
    reasons: list[str] = []
    if shared_history:
        reasons.append(f"shares {join_genres(shared_history)} with titles you already watched")
    elif shared_pref:
        reasons.append(f"matches your preferred {join_genres(shared_pref)}")
    if tower_match is not None:
        if tower_match >= 0.7:
            reasons.append("sits close to your taste in the two-tower space")
        elif tower_match >= 0.5:
            reasons.append("has a moderate two-tower match to your history")
        elif lane == "retrieval":
            reasons.append("was retrieved by two-tower similarity")
    if popularity is not None and popularity >= 0.55:
        reasons.append("is popular with other viewers")
    if not reasons:
        reasons.append("was selected from the candidate pool for this user")

    lead = reasons[0][0].upper() + reasons[0][1:]
    if len(reasons) == 1:
        return lead + "."
    if len(reasons) == 2:
        return f"{lead}, and {reasons[1]}."
    return f"{lead}; " + "; ".join(reasons[1:-1]) + f"; and {reasons[-1]}."


def explanation_factors(
    item_genres: str | list[str],
    history_genres: set[str],
    preferred_genres: set[str] | None = None,
    *,
    tower_match: float | None = None,
    popularity: float | None = None,
    genre_overlap: float | None = None,
    ranker_score: float | None = None,
    cold_start: bool = False,
    already_seen: bool = False,
) -> list[dict[str, float | str]]:
    genres = item_genres if isinstance(item_genres, list) else split_genres(item_genres)
    preferred = preferred_genres or set()
    factors: list[dict[str, float | str]] = []
    if already_seen:
        factors.append(
            {
                "name": "already_seen",
                "value": 1.0,
                "detail": "This title is already in the user's train history.",
            }
        )
    if cold_start:
        factors.append(
            {
                "name": "cold_start",
                "value": 1.0,
                "detail": "Unknown user; the service falls back to catalog popularity.",
            }
        )
    shared_history = [genre for genre in genres if genre in history_genres]
    if shared_history:
        factors.append(
            {
                "name": "history_genre",
                "value": len(shared_history) / max(len(genres), 1),
                "detail": f"Shares {join_genres(shared_history)} with titles already watched.",
            }
        )
    shared_pref = [genre for genre in genres if genre in preferred]
    if shared_pref:
        factors.append(
            {
                "name": "preferred_genre",
                "value": len(shared_pref) / max(len(genres), 1),
                "detail": f"Matches preferred {join_genres(shared_pref)}.",
            }
        )
    if tower_match is not None:
        factors.append(
            {
                "name": "tower_match",
                "value": unit_interval(tower_match),
                "detail": "Two-tower cosine mapped onto a unit match score.",
            }
        )
    if genre_overlap is not None:
        factors.append(
            {
                "name": "genre_overlap",
                "value": unit_interval(genre_overlap),
                "detail": "Overlap between the user's preferred genres and this title.",
            }
        )
    if popularity is not None:
        factors.append(
            {
                "name": "popularity",
                "value": unit_interval(popularity),
                "detail": "Train-set popularity relative to the most watched title.",
            }
        )
    if ranker_score is not None:
        factors.append(
            {
                "name": "ranker_score",
                "value": unit_interval(ranker_score),
                "detail": "Second-stage ranker probability for this candidate.",
            }
        )
    if not factors:
        factors.append(
            {
                "name": "candidate_pool",
                "value": 0.0,
                "detail": "Selected from the candidate pool for this request.",
            }
        )
    return factors


def why_similar(
    seed_title: str,
    seed_genres: str | list[str],
    neighbor_genres: str | list[str],
    match_score: float,
) -> str:
    seed = seed_genres if isinstance(seed_genres, list) else split_genres(seed_genres)
    neighbor = neighbor_genres if isinstance(neighbor_genres, list) else split_genres(neighbor_genres)
    shared = [genre for genre in neighbor if genre in set(seed)]
    closeness = "close" if match_score >= 0.7 else "related"
    if shared:
        return (
            f"{closeness.capitalize()} item-tower neighbor of {seed_title}; "
            f"shares {join_genres(shared)}."
        )
    return f"{closeness.capitalize()} item-tower neighbor of {seed_title} in embedding space."
