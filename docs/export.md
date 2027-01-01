# Recommendation export

`GET /recommend/export` scores a user with the same options as `GET /recommend` and downloads the ranked list.

- `format=json` (default) returns an attachment with user, strategy, and ranked titles.
- `format=csv` returns `rank`, `item_id`, `title`, `year`, `genres`, `match_percent`, and `why`.
- Any other format returns 400.

The dispatch page has Export JSON and Export CSV buttons. Each button downloads the current user, `k`, genre, year window, retrieve width, diversify setting, diversity strength, and similarity.
