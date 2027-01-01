# Recommendation queue

A viewer can step through a short recommendation queue for the current user and record the current title as viewed.

## Building the queue

`GET /users/{id}/queue?k=&refresh=` returns a short ranked queue, the current index, and the current title. The default length is 6, and `k` can be 1 to 8. The first request, or `refresh=true`, fills the queue from the same ranking path as `/recommend`.

The queue is stored in `artifacts/recommendation_queue.json` (gitignored).

## Stepping and viewing

`POST /users/{id}/queue/next` moves to the next title. `POST /users/{id}/queue/back` moves to the previous title. Both stop at the ends of the queue.

`POST /users/{id}/queue/view` records the current title on the recently viewed list.

The dispatch page has a Recommendation queue panel with Back, Next, Mark viewed, and Refresh queue.

Catalog search for `lantern` still returns Lantern District and Paper Lanterns.
