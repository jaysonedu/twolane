from twolane.explain import (
    cosine_to_match_score,
    explanation_factors,
    match_percent,
    unit_interval,
    why_recommended,
    why_similar,
)


def test_cosine_maps_onto_unit_interval() -> None:
    assert cosine_to_match_score(-1.0) == 0.0
    assert cosine_to_match_score(0.0) == 0.5
    assert cosine_to_match_score(1.0) == 1.0
    assert cosine_to_match_score(-1.4) == 0.0
    assert cosine_to_match_score(1.8) == 1.0
    mapped = cosine_to_match_score(-0.22)
    assert 0.0 <= mapped <= 1.0
    assert match_percent(mapped) == 39
    assert unit_interval(1.4) == 1.0
    assert unit_interval(-0.2) == 0.0


def test_why_text_mentions_shared_history_genres() -> None:
    text = why_recommended(
        "Drama|Animation",
        {"Drama", "Comedy"},
        {"Drama"},
        tower_match=0.82,
        popularity=0.7,
        lane="ranking",
    )
    assert "Drama" in text
    assert "history" in text.lower() or "watched" in text.lower()
    assert text.endswith(".")
    assert "TODO" not in text


def test_why_text_for_cold_start_mentions_popularity() -> None:
    text = why_recommended(
        "Comedy",
        set(),
        set(),
        popularity=0.9,
        cold_start=True,
        lane="popularity",
    )
    assert "popular" in text.lower() or "favorite" in text.lower()
    assert "history" in text.lower()


def test_explanation_factors_include_history_and_tower() -> None:
    factors = explanation_factors(
        "Drama|Animation",
        {"Drama"},
        {"Animation"},
        tower_match=0.81,
        popularity=0.4,
        genre_overlap=0.5,
        ranker_score=0.66,
    )
    names = [factor["name"] for factor in factors]
    assert "history_genre" in names
    assert "preferred_genre" in names
    assert "tower_match" in names
    assert "ranker_score" in names
    for factor in factors:
        assert 0.0 <= float(factor["value"]) <= 1.0
        assert str(factor["detail"]).strip()


def test_why_similar_mentions_seed_title_and_shared_genre() -> None:
    text = why_similar("Night Shift Radio", "Drama|Sci-Fi", "Drama|Mystery", 0.81)
    assert "Night Shift Radio" in text
    assert "Drama" in text
    assert text.endswith(".")
