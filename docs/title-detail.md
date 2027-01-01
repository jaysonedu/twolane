# Title detail

Open a catalog or recommended title to see its catalog fields, item-tower neighbors, and the actions already on its card.

## Endpoint

`GET /items/{item_id}/detail?k=` returns title, genres, year, train popularity, mean rating, train interaction count, similar titles, and the card action names. Unknown ids return 404.

`GET /items/{item_id}` still returns the catalog fields alone.

## Dispatch

Click a title, or use Open on a catalog or lane card, to fill the drawer from `/items/{item_id}/detail`. The drawer lists Save, Prefer, Seed, Note, Browse genre, Like, Hide, and Why. Similar titles in that drawer open the neighbor's own detail. Opening a title records it on the recently viewed list. Why still opens the recommendation factors. Watchlist Similar still opens neighbors for a saved title.

Catalog search is unchanged: `q=lantern` still returns Lantern District and Paper Lanterns.
