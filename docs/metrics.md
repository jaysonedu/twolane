# Offline metrics page

`GET /metrics` still returns JSON: live latency, offline evaluate files, catalog size, and the user-vector cache.

`GET /metrics/view` serves a separate page that reads that JSON and shows:

- Recall@10, NDCG@10, coverage@10, and user count for each offline model
- live p50 and p95 after recommend traffic
- catalog size and cache hits, misses, and size

Write the offline files with `python -m twolane evaluate --model all`. If those files are missing, the page says to run evaluate. The dispatch header links to this page.

## Coverage, diversity, and popularity bias

`GET /metrics/beyond-accuracy?k=10` and `python -m twolane beyond-accuracy -k 10` score the same held-out users as `evaluate`, up to 200 users. The service computes the report on first request and caches it per `k`. It uses the trained preferences and ignores live taste edits.

| metric | meaning |
| --- | --- |
| `coverage` | Share of the catalog recommended to at least one user. |
| `tail_coverage` | Coverage over titles outside the most popular 20% (the head). |
| `gini` | Inequality of exposure across the catalog. 0 is even. |
| `diversity` | Mean intra-list genre distance. |
| `avg_popularity` | Mean train interactions of recommended titles. |
| `head_share` | Share of recommended slots taken by head titles. Compare with `train_head_share`. |
| `popularity_lift` | Per-user relative change in mean popularity from history to recommendations. |

The report covers each model and a genre-based diversity sweep over the ranked lists. The metrics page shows both tables.

Sample results at k=10. The 13 head titles hold 25.6% of train interactions.

| model | coverage | tail coverage | gini | diversity | avg popularity | head share | lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| popularity | 0.406 | 0.255 | 0.765 | 0.833 | 35.8 | 0.867 | +20.7% |
| two-tower | 1.000 | 1.000 | 0.117 | 0.785 | 28.2 | 0.180 | -5.3% |
| two-tower+ranker | 1.000 | 1.000 | 0.224 | 0.779 | 30.5 | 0.287 | +2.8% |
