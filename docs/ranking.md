# Retrieval, filters, and diversity

Lane 1 still retrieves nearest unseen titles from the item-tower index. This slice adds controls around that pool and an optional second-pass diversity rerank.

## Retrieve width

`GET /recommend` accepts `retrieve_k`. The default stays 40. Values are clamped so the pool is at least `k` and no larger than the catalog. Genre or year filters still search the full catalog, then keep the requested width.

## Year window

`year_min` and `year_max` keep titles whose catalog year falls in the closed interval. Combined with `genre`, every lane (retrieval, ranking, and the popularity shoulder) uses the same window. An empty result sets a filter message.

## MMR diversity

`diversify=true` reranks the second-stage list with maximal marginal relevance. Each step picks the title that mixes ranker score with distance from titles already chosen. `mmr_lambda` in `[0, 1]` weights relevance; the default is `0.7`. Similarity is item-tower cosine, falling back to genre Jaccard when a vector is missing.

The payload includes `diversity`, the mean pairwise genre distance of the ranked list. Retrieval lane order stays the tower ranking so the two lanes remain comparable.
