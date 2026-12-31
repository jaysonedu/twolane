# Dispatch UI

The page at `/` is a single static file served by FastAPI. It keeps the two-lane identity: teal for retrieval, orange for ranking, and yellow lane paint on asphalt.

## Layout

1. Controls choose a known user, an optional unknown id, and `k`.
2. Genre chips call `/recommend` again with `genre`. The **All genres** chip omits the filter.
3. The history rail lists recent train titles from the recommend payload.
4. Lane 1 shows the top `k` retrieval candidates with cosine mapped to a match percentage. The status line still reports how many candidates the tower retrieved.
5. Lane 2 shows the ranker's ordered list and rank probability.
6. The shoulder lists the popularity baseline for the same user and filter.
7. Clicking a card opens a drawer of `/similar` neighbors from the item tower.

## Empty and cold-start states

Unknown users skip personal history. The history rail explains the cold start, a banner reports the popularity fallback, and both lanes show the same popularity titles. If a genre filter removes every unseen title, each lane shows an empty-state panel instead of a blank track.

## Query helpers

The UI reads optional query parameters so a reviewer can open a prepared view: `user_id`, `cold`, `k`, `genre`, and `similar`.
