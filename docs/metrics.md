# Offline metrics page

`GET /metrics` still returns JSON: live latency, offline evaluate files, catalog size, and the user-vector cache.

`GET /metrics/view` serves a separate page that reads that JSON and shows:

- Recall@10, NDCG@10, coverage@10, and user count for each offline model
- live p50 and p95 after recommend traffic
- catalog size and cache hits, misses, and size

Write the offline files with `python -m twolane evaluate --model all`. If those files are missing, the page says to run evaluate. The dispatch header links to this page.
