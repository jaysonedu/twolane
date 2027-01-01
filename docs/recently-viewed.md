# Recently viewed

Opening a title records it for the current user. The dispatch page lists those titles and can reopen one.

## Recording a view

`POST /users/{id}/recent/{item_id}` records that the user opened the title. Reopening the same title moves it to the front. Unknown titles return 404. The store keeps the 12 newest titles per user in `artifacts/recent.json` (gitignored).

## Reading the list

`GET /users/{id}/recent` returns recently viewed titles newest first, with title, year, and genres. Reopen on a card, or clicking the card, opens title detail again.

Recently viewed titles do not change retrieval or ranking. Catalog search for `lantern` still returns Lantern District and Paper Lanterns.
