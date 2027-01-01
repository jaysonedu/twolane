# Retrieval, filters, and diversity

Lane 1 still retrieves nearest unseen titles from the item-tower index. This slice adds controls around that pool and an optional second-pass diversity rerank.

## Retrieve width

`GET /recommend` accepts `retrieve_k`. The default stays 40. Values are clamped so the pool is at least `k` and no larger than the catalog. Genre or year filters still search the full catalog, then keep the requested width.

## Year window

`year_min` and `year_max` keep titles whose catalog year falls in the closed interval. Combined with `genre`, every lane (retrieval, ranking, and the popularity shoulder) uses the same window. An empty result sets a filter message.

## MMR diversity

`diversify=true` reranks the second-stage list with maximal marginal relevance. Each step picks the title that mixes ranker score with distance from titles already chosen. `mmr_lambda` in `[0, 1]` weights relevance; the default is `0.7`. Similarity is item-tower cosine, falling back to genre Jaccard when a vector is missing.

The payload includes `diversity`, the mean pairwise genre distance of the ranked list. Retrieval lane order stays the tower ranking so the two lanes remain comparable.

## Adjustable diversity

`diversity_strength` in `[0, 1]` turns reranking on and sets `mmr_lambda = 1 - diversity_strength`. Zero keeps the plain ranking. `similarity` chooses how titles are compared: `embedding` (item-tower cosine, the API default), `genre` (Jaccard), or `blend` (an even mix). `/recommend`, `/recommend/export`, and `/recommend/batch` all accept both options.

In this mode relevance is min-max scaled within the candidate pool, and the popularity fallback draws from a wider pool. Requests that only use `diversify` and `mmr_lambda` behave as before.

The response adds `diversity_report`, which compares the reranked list with the plain top `k`: diversity, mean scaled relevance, distinct genres, and the number of replaced titles.

`GET /recommend/diversity-sweep` returns the same measures at strengths 0, 0.25, 0.5, 0.75, and 1. It accepts the `/recommend` filters and does not write to recommendation history.

On the sample model, averaged over 120 users at k=10 with genre similarity:

| strength | diversity | scaled relevance | replaced |
| --- | ---: | ---: | ---: |
| 0 | 0.779 | 0.860 | 0.0 |
| 0.25 | 0.802 | 0.851 | 1.0 |
| 0.5 | 0.834 | 0.810 | 1.8 |
| 0.75 | 0.891 | 0.666 | 3.5 |
| 1 | 0.897 | 0.407 | 7.0 |
