# Catalog sort

The catalog can be ordered by title, year, or genre. Sorting changes the catalog page only. Recommendation lanes keep their retrieve-then-rank order.

## Endpoint

`GET /catalog?sort=` accepts `title`, `year`, or `genre`.

- `title` orders A to Z, then by item id.
- `year` orders newest first, then by item id.
- `genre` orders by the first genre name, then title, then item id.

An empty or omitted `sort` keeps the previous catalog order: prefix matches first when searching, otherwise newest year first. Unknown sort values return 400.

The dispatch catalog panel has a Sort control. Changing it reloads the catalog and does not rerun the lanes.

Catalog search for `lantern` with the default sort still returns Lantern District and Paper Lanterns.
