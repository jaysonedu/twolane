# Watchlist

A viewer can save a catalog or dispatch title and open that list later. The watchlist is a session log, not a ranking signal.

## Saving titles

`POST /watchlist` accepts `{user_id, item_id}`. Unknown titles return 404. Saving the same title twice leaves one row. `DELETE /users/{user_id}/watchlist/{item_id}` drops that title. Unknown titles still return 404.

Events append to `artifacts/watchlist.jsonl` (gitignored). The latest add or remove for a user-item pair wins.

## Opening the list

`GET /users/{user_id}/watchlist` returns saved titles newest first, with catalog title, year, and genres. The dispatch page shows that list under the history rails. Catalog cards and lane cards both offer Save. A saved card shows Saved. Remove drops the title from the open list.

## Similar titles from a saved title

`GET /users/{user_id}/watchlist/{item_id}/similar?k=` returns item-tower neighbors for a title that is currently on that user's watchlist. Unknown titles return 404. A title that is not saved also returns 404. Similar on a watchlist card opens those neighbors in the drawer. Clicking the saved card opens title detail with catalog fields, similar titles, and card actions.

Catalog search is unchanged: `q=lantern` still returns Lantern District and Paper Lanterns.
