# twolane

[![CI](https://github.com/jaysonedu/twolane/actions/workflows/ci.yml/badge.svg)](https://github.com/jaysonedu/twolane/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Two-lane recommender: retrieve with a two-tower model, rank the candidates, then serve the list.

A reviewer can train on the bundled sample, request recommendations for a user, and inspect ranked items next to offline metrics.

## Problem

Given a user's interaction history, return a short ranked list of items they have not seen. The first lane has to recall the held-out item; the second lane has to put stronger candidates first. Unknown users still get a usable popularity list.

## Architecture

![twolane architecture](docs/architecture.svg)

1. **Prepare** — load `data/sample/` (or optional MovieLens 100k) and split by time.
2. **Retrieve** — user and item towers, then nearest-neighbor candidate generation.
3. **Rank** — gradient-boosted second stage on tower score, popularity, and genre overlap.
4. **Serve** — FastAPI `/recommend` and a two-lane UI.

```
user history ──► user tower ──► query vector
item catalog ──► item tower ──► embedding index ──► candidates ──► ranker ──► top-k
```

## Quick start

Training is CPU-only and finishes in well under two minutes on the sample.

PowerShell:

```powershell
python -m pip install -e ".[dev]"
python -m twolane prepare
python -m twolane train
python -m twolane evaluate --model all
python -m twolane serve
```

bash:

```bash
python -m pip install -e ".[dev]"
python -m twolane prepare
python -m twolane train
python -m twolane evaluate --model all
python -m twolane serve
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Default data is `data/sample/` and works offline. Optional MovieLens 100k: `python scripts/download_movielens.py`, then `python -m twolane prepare --source movielens`.

Docker:

```powershell
docker compose up --build
```

```bash
docker compose up --build
```

## Results

Leave-one-out by time on the bundled sample, k=10, from `python -m twolane evaluate --model all` after training:

| model | Recall@10 | NDCG@10 | coverage@10 |
| --- | ---: | ---: | ---: |
| popularity | 0.167 | 0.066 | 0.406 |
| two-tower | 0.433 | 0.232 | 1.000 |
| two-tower + ranker | 0.467 | 0.251 | 1.000 |

On this machine, `/recommend` latency after 33 requests was about **60 ms p50** and **83 ms p95**. `GET /metrics` reports live p50/p95 for the current process.

## Design notes

See [docs/design.md](docs/design.md) for the two-tower objective, in-batch negatives, candidate generation versus ranking, metrics, and serving. Split: each user's last interaction is test, the previous one is validation, and earlier events are train.

Cold start: if `user_id` is not in the trained catalog, `/recommend` returns the popularity list and sets `cold_start: true`. The UI shows that banner.

## Limitations

- Catalog and traffic are demo-scale. Coverage hits 1.0 because 40 retrieved candidates already span this 64-item sample.
- Towers use ids and genres, not session context or text encoders.
- The numpy index is exact brute force. FAISS is unnecessary at this size.
- Latency numbers are local CPU measurements, not a production SLO.
- MovieLens download depends on GroupLens availability and their research terms.

## Layout

```
twolane/
  data/sample/          bundled users, items, interactions
  docs/                 design notes and architecture diagram
  scripts/              sample generator and optional MovieLens download
  src/twolane/          package, CLI, FastAPI app, UI
  tests/                split, metrics, model, retrieval, ranker, API
  Dockerfile
  docker-compose.yml
```

## License

MIT. See [LICENSE](LICENSE).
