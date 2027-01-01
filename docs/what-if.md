# What-if simulation

`POST /users/{id}/what-if` shows how a known user's recommendations would change if titles were added to or removed from their history. Nothing is saved.

```json
{"add_item_ids": [16, 41], "remove_item_ids": [4], "k": 8, "influence": 0.5}
```

`GET /users/{id}/what-if` lists the full history and the titles available to add. A simulation takes up to 10 edits.

## How edits reach the model

The user tower reads a learned user id and a genre vector, so history edits are applied as deltas on top of the served representation:

1. Each genre's weight moves by `influence × sign(net) × sqrt(|net|)`, where `net` is added minus removed titles in that genre, and is clipped to `[0, 1]`.
2. The change in the user-tower output is added to the served query vector.
3. Added titles are excluded from results and removed titles become eligible again. Hidden, disliked, and preferred titles stay excluded.
4. Retrieval and ranking rerun on a copy of the feature store.

With no edits the simulated list equals the `/recommend` list. Removing a title whose genres already have zero weight only makes that title eligible again. This is an inference-time approximation and does not retrain the user embedding.

The response includes both lists, rank moves, entered and dropped titles, overlap, genre shifts, and the cosine distance the query moved.

## Measured effect

For each of 120 sample users, titles from one genre outside their preferences were added (k=10).

| added | influence | list kept | titles in that genre, before → after |
| ---: | ---: | ---: | --- |
| 1 | 0.5 | 0.84 | 1.12 → 1.60 |
| 1 | 0.75 | 0.61 | 1.12 → 3.30 |
| 3 | 0.25 | 0.82 | 1.34 → 1.97 |
| 3 | 0.5 | 0.64 | 1.34 → 3.48 |
| 3 | 1.0 | 0.46 | 1.34 → 2.58 |
