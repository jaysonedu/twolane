# Saved searches

A viewer can save a catalog search and run it again from a list. Saved searches change the catalog panel only. They do not rerun the recommendation lanes.

## Saving a search

`POST /users/{id}/saved-searches` accepts `{query, genre, sort}`. The search needs a title query or a catalog genre. `sort` can be empty, `title`, `year`, or `genre`. Saving the same query, genre, and sort again moves that search to the front. The store keeps 12 searches per user in `artifacts/saved_searches.json` (gitignored).

Empty searches and unknown sort values return 400.

## Running a search

`GET /users/{id}/saved-searches` lists saved searches newest first. `POST /users/{id}/saved-searches/{search_id}/run` returns the saved filters and a catalog page for those filters. `DELETE /users/{id}/saved-searches/{search_id}` drops one search.

The dispatch page has Save search on the catalog panel and a Saved searches list with Run.

Catalog search for `lantern` still returns Lantern District and Paper Lanterns.
