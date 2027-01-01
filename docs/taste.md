# Taste profile

Each user starts with the catalog `preferred_genres` from `users.csv`. The taste profile lets a reviewer show and edit those genres, plus a short list of preferred titles. Recommendations read the edited profile.

## Reading and editing

`GET /users/{id}/taste` returns catalog defaults, the active preferred genres, preferred titles, and whether the profile was edited.

`PUT /users/{id}/taste` accepts `{preferred_genres, preferred_item_ids}`. Unknown genres return 400. Unknown titles return 404. At most eight preferred titles are stored. Edits write `artifacts/taste.json` (gitignored).

## How recommendations use taste

For a known user, the service writes the edited genres into the user-tower genre vector and clears that user's cached query vector. Preferred titles are blended into the query (`0.65` user tower + `0.35` mean item-tower vector) and dropped from later lists. The ranker also sees the updated genre overlap. Explanations use the same preferred genres.

Unknown users can still save a taste profile. A new user with no history can also pick seed titles; see [cold-start.md](cold-start.md).
