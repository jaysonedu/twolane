from twolane.diversity import genre_jaccard, intra_list_diversity, mmr_rerank


def test_mmr_prefers_a_less_similar_second_item() -> None:
    # Items 1 and 2 are near-duplicates; item 3 is relevant but different.
    similarity = {
        (1, 2): 0.99,
        (2, 1): 0.99,
        (1, 3): 0.05,
        (3, 1): 0.05,
        (2, 3): 0.05,
        (3, 2): 0.05,
    }

    def sim(left: int, right: int) -> float:
        if left == right:
            return 1.0
        return similarity.get((left, right), 0.0)

    ranked = mmr_rerank([1, 2, 3], [0.95, 0.93, 0.80], sim, k=2, lambda_=0.3)
    assert ranked[0] == 1
    assert ranked[1] == 3


def test_mmr_lambda_one_keeps_relevance_order() -> None:
    def sim(left: int, right: int) -> float:
        return 1.0 if left == right else 0.9

    ranked = mmr_rerank([4, 5, 6], [0.2, 0.9, 0.5], sim, k=3, lambda_=1.0)
    assert ranked == [5, 6, 4]


def test_genre_diversity_is_higher_for_mixed_lists() -> None:
    mixed = intra_list_diversity(["Drama", "Comedy", "Horror"])
    tight = intra_list_diversity(["Drama", "Drama|Mystery", "Drama"])
    assert mixed > tight
    assert genre_jaccard("Drama|Sci-Fi", "Drama") == 0.5
