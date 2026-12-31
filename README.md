# twolane

Two-lane recommender: retrieve with a two-tower model, then rank, then serve.

## Problem

Given a user's interaction history, return a short ranked list of items they have not seen. The system has to stay fast enough for an online request and still beat a popularity baseline on held-out interactions.

## Architecture

1. **Prepare** — load the bundled sample (or optional MovieLens 100k), split by time.
2. **Retrieve** — two-tower embeddings, nearest-neighbor candidate generation.
3. **Rank** — second-stage model over retrieved candidates.
4. **Serve** — FastAPI `/recommend` plus a two-lane UI.

```
user history ──► user tower ──► query vector
item catalog ──► item tower ──► embedding index ──► candidates ──► ranker ──► top-k
```

## Quick start

PowerShell:

```powershell
python -m pip install -e ".[dev]"
python -m twolane prepare
python -m twolane train
python -m twolane evaluate --model ranked
python -m twolane serve
```

bash:

```bash
python -m pip install -e ".[dev]"
python -m twolane prepare
python -m twolane train
python -m twolane evaluate --model ranked
python -m twolane serve
```

Default data is `data/sample/` and works offline. Optional MovieLens 100k: `python scripts/download_movielens.py`, then `python -m twolane prepare --source movielens`.

## Results

Offline metrics on the bundled sample (leave-one-out by time, k=10):

| model | Recall@10 | NDCG@10 | coverage@10 |
| --- | ---: | ---: | ---: |
| popularity | 0.167 | 0.066 | 0.406 |
| two-tower | 0.433 | 0.232 | 1.000 |
| two-tower + ranker | 0.500 | 0.245 | 1.000 |

CPU training on the sample finishes in well under two minutes. After `serve`, `GET /metrics` reports p50 and p95 latency for `/recommend`.

## Design notes

See [docs/design.md](docs/design.md) for the two-tower objective, negatives, candidate generation versus ranking, metrics, and serving.

## Limitations

This is a CPU-scale demo. Catalog size, feature richness, and latency numbers reflect the bundled sample, not a production traffic mix.

## Layout

```
twolane/
  data/sample/     bundled interactions
  docs/            design notes
  src/twolane/     package and CLI
  tests/           unit and API tests
```

## License

MIT. See [LICENSE](LICENSE).
