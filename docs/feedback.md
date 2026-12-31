# History and feedback

Train history is still the offline log from the time split. Live events sit on top of that log so a session can hide or like a title without retraining.

## Events

`POST /feedback` accepts `{user_id, item_id, event}` where `event` is `like`, `dislike`, `hide`, or `click`. Unknown titles return 404. Unknown event names return 400.

Events append to `artifacts/feedback.jsonl` (gitignored). The latest event for a user-item pair wins. `hide` and `dislike` remove that title from later retrieval, ranking, and the popularity shoulder for the same user. `like` and `click` are recorded and shown, and they do not change the ranker in this slice.

## Reading feedback

- `GET /users/{id}` includes a `feedback` list next to train history.
- `GET /users/{id}/feedback` returns only the live events.
- `/recommend` includes the same `feedback` list so the dispatch page can show what the session already marked.

Unknown users can still record feedback. Their popularity fallback also drops hidden or disliked titles.
