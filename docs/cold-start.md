# Cold start

Unknown users with no saved picks still get the popularity fallback and `strategy: popularity`. A new user can pick a few catalog titles and receive seeded recommendations instead.

## Picking titles

`POST /users/{id}/cold-start` accepts `{item_ids}` with one to five catalog titles. Unknown titles return 404. Picks write `artifacts/cold_start.json` (gitignored). `GET /users/{id}/cold-start` returns the saved titles.

`GET /recommend` also accepts `seed_item_ids` as a comma-separated list. Those ids are saved, then used for the current request.

## Seeded recommendations

The query vector is the mean item-tower embedding of the picked titles. Retrieval searches that vector, drops the seed titles, and ranks remaining neighbors by match score. The payload sets `cold_start: true`, `seeded: true`, and `strategy: seeded`. The popularity shoulder stays on the page for comparison.

The dispatch page shows a Cold start panel. Seed on a catalog card adds a pick. Seed recommendations saves the picks and reruns both lanes.
