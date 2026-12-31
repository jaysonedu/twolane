# Serving

`python -m twolane serve` loads trained artifacts and answers the HTTP API. This slice adds readiness, request ids, batch scoring, and a small user-vector cache.

## Readiness

- `GET /health` still reports process liveness after artifacts load.
- `GET /ready` checks processed train data, `two_tower.pt`, `item_index.npz`, and `ranker.joblib`. Missing files return 503 with the check map.

## Request ids

Every response includes `X-Request-ID`. Callers may send that header; otherwise the service generates one. The id is for tracing a single request through logs and the UI.

## Batch recommend

`POST /recommend/batch` accepts up to 16 `user_ids` plus the same ranking options as `GET /recommend`. The payload returns one result object per user, including cold-start fallbacks.

## User-vector cache

Known-user encoding is cached in process memory. `/metrics` reports cache hits, misses, and size. The cache does not change scores; it only avoids repeating the user-tower forward pass.
