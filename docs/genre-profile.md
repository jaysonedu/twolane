# Genre profile

Each user has a genre profile built from train history. The profile lists the genres that appear most often on titles that user has already seen. It does not edit taste preferences and does not rerun the recommendation lanes.

## Endpoint

`GET /users/{id}/genre-profile` returns history title count, every history genre with title counts and shares, and the top five genres.

An unknown user returns an empty genre list.

## Catalog

Choosing a top genre on the dispatch page opens the catalog for that genre. Catalog genre browse then shows matching titles. The recommendation-lane genre chips stay unchanged.

Catalog search for `lantern` still returns Lantern District and Paper Lanterns when no catalog genre is selected.
