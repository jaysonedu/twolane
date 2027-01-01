# Title notes

A viewer can leave a short note on a catalog title or a recommended title. Notes are personal reminders. They do not change retrieval or ranking.

## Saving a note

`PUT /users/{id}/notes/{item_id}` accepts `{note}`. The text is collapsed to a single line and must be 1 to 180 characters. Unknown titles return 404. Empty or oversized notes return 400.

`GET /users/{id}/notes/{item_id}` returns the catalog title and the saved note, or an empty note when none exists. `DELETE /users/{id}/notes/{item_id}` clears that note.

Notes write `artifacts/notes.json` (gitignored). One note is kept per user and title.

## Reading notes

`GET /users/{id}/notes` lists saved notes newest first, with title, year, genres, and note text. The dispatch page shows that list under the watchlist. Catalog cards and lane cards both offer Note. A saved note also appears on those cards.

Catalog search is unchanged: `q=lantern` still returns Lantern District and Paper Lanterns.
