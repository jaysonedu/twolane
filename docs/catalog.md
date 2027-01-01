# Catalog and data

twolane serves a bundled sample catalog of 120 users and 64 original titles. `prepare` validates the tables, writes the time split, and records catalog stats.

## Validation

`load_sample` and `load_movielens` reject:

- duplicate `user_id` or `item_id` values
- empty item titles
- interactions that point at unknown users or items

Failed loads raise `ValueError` before any split is written.

## Stats

`python -m twolane prepare` writes `artifacts/processed/catalog_stats.json` with user, item, and interaction counts, genre histogram, year range, sparsity, and mean rating.

`python -m twolane catalog` prints those stats plus a short item page. Optional flags: `--query`, `--genre`, `--limit`.

## Serving

| endpoint | purpose |
| --- | --- |
| `GET /catalog?q=&genre=&year_min=&year_max=&limit=&offset=&sort=` | Page through the catalog. `q` keeps titles that contain the query, with prefix matches first. Empty filters return the full catalog. `genre` browses titles tagged with that genre. `sort` can be `title`, `year`, or `genre` and does not change recommendation order. |
| `GET /catalog/genres` | Genre names and title counts for catalog browse. |
| `GET /catalog/years` | Release years and title counts for catalog browse. |
| `GET /catalog/stats` | Counts, genre histogram, year range, and sparsity for the loaded split. |
| `GET /items/{item_id}` | Title, genres, year, train popularity, and mean rating. Unknown ids return 404. |
| `GET /items/{item_id}/detail` | Catalog fields, similar titles, and the card action names for one title. |

The dispatch catalog panel lists those genre counts. Choosing a genre browses that slice of the catalog and leaves the recommendation-lane genre chips unchanged. The same panel lists year counts. Choosing a year browses titles from that year and leaves the recommendation lanes unchanged. Catalog sort orders titles by title, year, or genre without changing the lanes. A saved search can store the current query, genre, and sort, then run that catalog page again. Catalog search for `lantern` still returns Lantern District and Paper Lanterns when no catalog genre or year is selected.
