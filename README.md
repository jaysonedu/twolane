# twolane

[![CI](https://github.com/jaysonedu/twolane/actions/workflows/ci.yml/badge.svg)](https://github.com/jaysonedu/twolane/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Two-lane recommender: retrieve with a two-tower model, rank the candidates, then serve the list.

A reviewer can train on the bundled sample, browse the catalog, inspect a user's train history, request explained recommendations, filter by genre or year, hide a title, and open item-tower neighbors from any card.

## Problem

Given a user's interaction history, return a short ranked list of items they have not seen. The first lane has to recall the held-out item; the second lane has to put stronger candidates first. Unknown users still get a usable popularity list.

## Architecture

![twolane architecture](docs/architecture.svg)

1. **Prepare** — load `data/sample/` (or optional MovieLens 100k) and split by time.
2. **Retrieve** — user and item towers, then nearest-neighbor candidate generation.
3. **Rank** — gradient-boosted second stage on tower score, popularity, and genre overlap.
4. **Serve** — FastAPI `/recommend`, `/similar`, catalog browse, and a two-lane UI with history, match scores, and why-text.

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

## Serving API

| endpoint | purpose |
| --- | --- |
| `GET /recommend?user_id=&k=&genre=&year_min=&year_max=&retrieve_k=&diversify=&seed_item_ids=` | Retrieve, rank, and explain titles. Empty filters leave the list unfiltered. `diversify=true` applies MMR after ranking. `diversity_strength` and `similarity` tune it. Unknown users with `seed_item_ids` get seeded neighbors instead of popularity. |
| `GET /recommend/export?user_id=&k=&format=` | Download the ranked list as JSON or CSV. |
| `GET /explain?user_id=&item_id=` | Retrieval and rank factors for one catalog title, including pool membership and neighbors. |
| `GET /users/{id}` | Recent train history, live feedback, preferred genres, and whether the user is known. |
| `GET /users/{id}/feedback` | Live like, hide, dislike, click, and restore events for that user. |
| `GET /users/{id}/hidden` | Titles currently hidden for that user, newest first. |
| `POST /users/{id}/hidden/{item_id}/restore` | Restore one hidden title so later lists can include it again. |
| `GET /users/{id}/recommendations` | Served recommendation lists for that user, newest first. |
| `GET /users/{id}/recent` | Titles the user opened, newest first. |
| `POST /users/{id}/recent/{item_id}` | Record that the user opened a title. |
| `GET /users/{id}/queue` | Short recommendation queue and the current title. |
| `POST /users/{id}/queue/next` | Step to the next title in the recommendation queue. |
| `POST /users/{id}/queue/back` | Step to the previous title in the recommendation queue. |
| `POST /users/{id}/queue/view` | Record the current queue title as viewed. |
| `GET /recommend/diversity-sweep?user_id=&k=&similarity=` | Diversity and relevance at five reranking strengths. |
| `GET /metrics/beyond-accuracy?k=` | Coverage, diversity, and popularity-bias metrics per model and diversity strength. |
| `POST /recommend/group` | One shared list for two to eight users, with per-member scores. |
| `GET /users/{id}/what-if` | History and available titles for a simulation. |
| `POST /users/{id}/what-if` | Compare recommendations before and after simulated history edits. |
| `GET /users/{id}/watchlist` | Titles saved from catalog or dispatch, newest first. |
| `POST /watchlist` | Save a catalog title to that user's watchlist. |
| `DELETE /users/{id}/watchlist/{item_id}` | Remove a title from the watchlist. |
| `GET /users/{id}/watchlist/{item_id}/similar` | Item-tower neighbors for a title saved on that watchlist. |
| `GET /users/{id}/notes` | Short notes saved on catalog or recommended titles. |
| `GET /users/{id}/notes/{item_id}` | One title note, empty when none is saved. |
| `PUT /users/{id}/notes/{item_id}` | Save a short note on a catalog or recommended title. |
| `DELETE /users/{id}/notes/{item_id}` | Clear a title note. |
| `GET /users/{id}/genre-profile` | Top genres from that user's train history, with title counts. |
| `GET /users/{id}/taste` | Genre and title preferences, including catalog defaults. |
| `PUT /users/{id}/taste` | Edit preferred genres and titles used by later recommendations. |
| `GET /users/{id}/cold-start` | Titles a new user picked for seeded recommendations. |
| `POST /users/{id}/cold-start` | Save one to five seed titles for a new user. |
| `POST /feedback` | Record a live event. Hide and dislike drop the title from later lists for that user. Restore clears a hide. |
| `GET /compare?left_user_id=&right_user_id=&k=` | Ranked lists for two users, plus shared history, shared titles, and genre overlap. |
| `GET /compare/titles?left_item_id=&right_item_id=` | Catalog fields for two titles, plus shared genres and genre overlap. |
| `GET /similar?item_id=&k=` | Item-tower neighbors for a catalog title. |
| `GET /catalog?q=&genre=&year_min=&year_max=&sort=` | Page through titles, optionally filtered by search, genre, or year. `sort` orders the catalog by title, year, or genre. |
| `GET /users/{id}/saved-searches` | Catalog searches saved for that user, newest first. |
| `POST /users/{id}/saved-searches` | Save a catalog query, genre, and sort. |
| `POST /users/{id}/saved-searches/{search_id}/run` | Run a saved catalog search and return matching titles. |
| `DELETE /users/{id}/saved-searches/{search_id}` | Drop one saved catalog search. |
| `GET /catalog/genres` | Genre names and title counts used to browse the catalog. |
| `GET /catalog/years` | Release years and title counts used to browse the catalog. |
| `GET /catalog/stats` | User, item, genre, year, and sparsity counts for the loaded split. |
| `GET /items/{item_id}` | One catalog title with train popularity and mean rating. |
| `GET /items/{item_id}/detail` | Catalog fields, similar titles, and card actions for one title. |
| `GET /genres` | Catalog genre names for the UI chips. |
| `GET /metrics` | Live latency plus offline evaluate files. |
| `GET /metrics/view` | HTML page for the offline evaluate table and live latency. |
| `GET /health` | Process liveness after artifacts load. |
| `GET /ready` | Artifact and processed-data checks. Returns 503 when a file is missing. |
| `POST /recommend/batch` | Score up to 16 users with the same ranking options as `/recommend`. |

Each recommended item keeps the raw model score for debugging and adds `match_score` in `[0, 1]`, `match_percent`, a short `why` string, and a `factors` list. See [docs/explanations.md](docs/explanations.md). Live events are documented in [docs/feedback.md](docs/feedback.md). Saved titles are documented in [docs/watchlist.md](docs/watchlist.md). Title notes are documented in [docs/notes.md](docs/notes.md). Editable taste is documented in [docs/taste.md](docs/taste.md). Seeded cold start is documented in [docs/cold-start.md](docs/cold-start.md). Served lists are documented in [docs/recommendation-history.md](docs/recommendation-history.md). Two-user comparison is documented in [docs/compare.md](docs/compare.md). List export is documented in [docs/export.md](docs/export.md). The metrics page is documented in [docs/metrics.md](docs/metrics.md). Serving operations are in [docs/serving.md](docs/serving.md). Every response carries `X-Request-ID`.

Docker:

```powershell
docker compose up --build
```

```bash
docker compose up --build
```

## Results

Leave-one-out by time on the bundled sample, k=10, from `python -m twolane evaluate --model all` on the trained sample artifacts:

| model | Recall@10 | NDCG@10 | coverage@10 |
| --- | ---: | ---: | ---: |
| popularity | 0.167 | 0.066 | 0.406 |
| two-tower | 0.433 | 0.232 | 1.000 |
| two-tower + ranker | 0.467 | 0.251 | 1.000 |

`GET /metrics` reports live p50/p95 for the current process after `/recommend` traffic.

`python -m twolane beyond-accuracy` adds tail coverage, Gini, diversity, and popularity-bias metrics. See [docs/metrics.md](docs/metrics.md).

## UI

![twolane dispatch UI](docs/images/dispatch.png)

The dispatch view keeps the two-lane layout: retrieval on lane 1, ranking on lane 2, and a popularity shoulder for comparison. A history rail shows recent train titles, and a live-feedback rail shows session likes and hides. A hidden-titles panel lists hides and restores one title. A watchlist rail keeps titles saved from catalog or a lane, and Similar on a saved title opens item-tower neighbors. A recently viewed rail records titles the user opens and can reopen one. A recommendation queue steps through a short ranked list and can record the current title as viewed. A title-notes panel keeps a short reminder on a catalog or recommended title. A taste profile shows and edits genre and title preferences that later recommendations use. A genre profile lists top genres from train history and opens the catalog for one genre. Genre chips, a year window, retrieve width, and an MMR toggle filter or rerank every lane. A title-compare panel shows two catalog titles side by side, including shared genres. A catalog panel searches the title table, browses titles by genre or year, and sorts the catalog by title, year, or genre. A saved searches list keeps a catalog search and runs it again. A diversity control sets reranking strength and similarity and previews the tradeoff with relevance. The metrics page also reports coverage, diversity, and popularity bias. A group panel builds one shared list for several users. A what-if panel simulates adding or removing history and compares the resulting list. Cards show match or rank percentages, a why-line, factor names, and Open / Like / Hide / Save / Note / Why buttons. Clicking a title opens catalog fields, similar titles, and the card actions. Why opens that drawer with the retrieval and rank factors behind the recommendation. Unknown users get a cold-start banner. With no picks they see a popularity fallback. After they pick a few titles, both lanes show seeded recommendations.

![similar-items drawer](docs/images/similar.png)

See [docs/ui.md](docs/ui.md) for the dispatch layout, empty states, and query helpers.

## Design notes

See [docs/design.md](docs/design.md) for the two-tower objective, in-batch negatives, candidate generation versus ranking, metrics, and serving. See [docs/catalog.md](docs/catalog.md) for table validation, catalog stats, and browse endpoints. See [docs/ranking.md](docs/ranking.md) for retrieve width, year filters, and MMR diversity. Split: each user's last interaction is test, the previous one is validation, and earlier events are train.

Cold start: if `user_id` is not in the trained catalog and the visitor has not picked titles, `/recommend` returns the popularity list and sets `cold_start: true`. After the visitor picks a few titles, `/recommend` returns item-tower neighbors of those picks with `strategy: seeded`. The UI shows that banner and an empty history rail.

![cold-start fallback](docs/images/cold-start.png)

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
  docs/                 design notes, catalog notes, ranking notes, explanation notes, feedback notes, serving notes, UI notes, architecture diagram, screenshots
  scripts/              sample generator and optional MovieLens download
  src/twolane/          package, CLI, FastAPI app, UI
  tests/                split, metrics, model, retrieval, ranker, diversity, explain, catalog, feedback, API
  Dockerfile
  docker-compose.yml
```

## License

MIT. See [LICENSE](LICENSE).
