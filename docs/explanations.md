# Explanations

Each recommended title already carries a short `why` sentence. This slice adds a structured factor list and a dedicated inspect endpoint.

## Factors

`factors` is a list of `{name, value, detail}` objects. Values sit in `[0, 1]` when they are scores. Names include:

- `history_genre` and `preferred_genre`
- `tower_match`, `genre_overlap`, `popularity`, `ranker_score`
- `already_seen` and `cold_start` when those conditions apply

Lane cards keep `why` for the UI and now also ship `factors` for a breakdown panel.

## Inspect one title

`GET /explain?user_id=&item_id=` scores any catalog title for a user, even if it was not in the current top-k list. The payload reports:

- whether the user is known and whether the title is already in train history
- two-tower score, ranker probability, and genre overlap when the user is known
- candidate-pool membership and retrieval rank
- the same `why` and `factors` fields as `/recommend`
- three item-tower neighbors

Unknown item ids return 404. Unknown users still get a popularity-side explanation with `cold_start: true`.
