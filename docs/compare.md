# Compare two users

`GET /compare?left_user_id=&right_user_id=&k=` scores both users with the same ranking path used by `/recommend` and returns the two payloads together.

The response also includes:

- `shared_history`: train titles both users have already seen
- `shared_recommendations`: titles that appear on both ranked lists
- `genre_overlap`: Jaccard overlap of each user's history and preferred genres
- `same_user`: true when both ids are the same

An unknown id still returns a popularity fallback on that side. Shared train history is empty when either user is unknown.

The dispatch page has a Compare two users panel. Choose a left user and a right user, then Compare users. The panel shows both ranked lists, the genre overlap, and the shared titles.
