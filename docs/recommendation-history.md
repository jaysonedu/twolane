# Recommendation history

Each `GET /recommend` call appends the served list to `artifacts/recommendation_history.jsonl`. The log is local to the running process artifacts and is gitignored with the other JSONL files.

## API

`GET /users/{user_id}/recommendations?limit=` returns that user's served lists, newest first. Each row includes the timestamp, `k`, genre, year window, strategy, cold-start flag, item ids, and titles.

Batch recommend records one row per user because it calls the same recommend path.

## UI

The dispatch page shows a Recommendation history rail under live feedback. After the lanes run, the rail reloads the current user's recent lists and shows the strategy, `k`, and the first titles from each list.
