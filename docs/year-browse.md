# Year browse

The catalog can be browsed by release year. Year browse changes the catalog panel only. It does not rerun the recommendation lanes, and it does not use the year window on the dispatch controls.

## Endpoint

`GET /catalog/years` returns each catalog year and how many titles it has, newest year first.

Choosing a year calls `GET /catalog?year_min=&year_max=` with that same year. **All years** clears the filter.

The dispatch catalog panel lists those year counts next to the genre chips.

Catalog search for `lantern` still returns Lantern District and Paper Lanterns when no catalog year is selected.
