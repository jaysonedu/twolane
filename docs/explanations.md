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

Unknown item ids return 404. Unknown users still get a popularity-side explanation with `cold_start: true`. If that visitor saved seed titles, `/explain` scores the title against the seed query and reports retrieval rank.

## Reason detail

The dispatch page adds a Why button on each lane card. Why opens one recommendation and shows:

- retrieval: candidate-pool membership, retrieval rank, tower score, and match score
- ranking: ranker score, genre overlap, popularity, and lane
- the structured `factors` list with values and details

`GET /explain` also returns `retrieval` and `ranking` objects so a reviewer can read the same breakdown without the page. Clicking the card itself still opens item-tower neighbors.
