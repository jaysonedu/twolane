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

Commands for PowerShell and bash will be filled in after the training and serving code lands.

## Results

Offline comparison of popularity, two-tower retrieval, and two-tower plus ranker will be reported from an actual run.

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
