# Dispatch UI

The page at `/` is a single static file served by FastAPI. The header links to `/metrics/view` for the offline metrics page. It keeps the two-lane identity: teal for retrieval, orange for ranking, and yellow lane paint on asphalt.

## Layout

1. Controls choose a known user, an optional unknown id, `k`, an optional year window, retrieve width, and an MMR diversify toggle. The diversity control above lane 2 sets strength and similarity, reports the change from the plain list, and previews five strengths from `/recommend/diversity-sweep`. Export JSON and Export CSV download the current ranked list.
2. Genre chips call `/recommend` again with `genre`. The **All genres** chip omits the filter.
3. The history rail lists recent train titles. A live-feedback rail lists like, hide, dislike, click, and restore events from this process. A recommendation-history rail lists the lists this process has already served for the current user.
4. The compare panel ranks two chosen users and reports shared train titles, shared ranked titles, and genre overlap. A title-compare panel shows two catalog titles side by side, including catalog fields and shared genres. Compare on a catalog card fills the next side.
5. The watchlist panel lists titles saved from catalog or a lane. Save on a catalog or dispatch card posts `/watchlist`. The list can be opened again after a later Run lanes. Similar on a saved card opens item-tower neighbors from `/users/{id}/watchlist/{item_id}/similar`. Remove drops a saved title.
6. The recently viewed panel lists titles the current user opened. Opening a title posts `/users/{id}/recent/{item_id}`. Reopen on a card opens that title again.
7. The recommendation queue steps through a short ranked list. Next and Back change the current title. Mark viewed posts `/users/{id}/queue/view` and records that title as recently viewed.
8. The hidden-titles panel lists titles whose latest event is hide. Restore posts `/users/{id}/hidden/{item_id}/restore` and reruns the lanes so the title can return.
9. The title-notes panel lists short notes. Note on a catalog or dispatch card fills the editor. Save note writes `/users/{id}/notes/{item_id}`. Clear drops a saved note.
10. The taste profile shows preferred genres and titles. Genre chips toggle, Prefer on a catalog card adds a title, and Save taste writes `/users/{id}/taste`. Later `/recommend` calls use the edited profile.
11. The genre profile lists a user's top genres from train history. Choosing a genre opens the catalog for that genre and leaves the recommendation lanes unchanged.
12. The Cold start panel lists titles a new user picked. Seed on a catalog card adds a pick. Seed recommendations posts `/users/{id}/cold-start` and reruns the lanes.
13. The catalog panel searches titles and reports catalog stats. Typing, Enter, or Search catalog refreshes the cards. A slower earlier catalog response is ignored, and every card title contains the current query. Catalog genre chips browse titles by genre from `/catalog/genres` without rerunning the lanes. Catalog year chips browse titles by year from `/catalog/years` without rerunning the lanes. A catalog sort control orders titles by title, year, or genre and leaves the recommendation lanes unchanged. Save search keeps the current catalog query, genre, and sort. The top genre chips still filter recommendations, and they also filter the catalog when no catalog genre is selected. Catalog cards also offer Open, Save for the watchlist, Prefer for the taste profile, Seed for cold start, Note, and Browse genre.
14. The saved searches panel lists catalog searches. Run applies that query, genre, and sort to the catalog and leaves the recommendation lanes unchanged. Drop removes a saved search. The group recommendations panel takes two to eight members and an aggregation method, then shows a shared list from `/recommend/group` with each member's score and satisfaction. The what-if panel adds or removes history titles for the current user and compares the current and simulated lists from `/users/{id}/what-if` without saving anything.
15. Lane 1 shows the top `k` retrieval candidates with cosine mapped to a match percentage. The status line still reports how many candidates the tower retrieved.
16. Lane 2 shows the ranker's ordered list and rank probability. Cards show why-text, factor names, and Open / Like / Hide / Save / Note / Why buttons.
17. The shoulder lists the popularity baseline for the same user and filter.
18. Clicking a card, or Open on a card, opens a drawer from `/items/{id}/detail` with catalog fields, similar titles, and the actions already on catalog and lane cards. The drawer stays hidden until that click, and Close clears it. Opening a title also records it on the recently viewed list. Like and Hide post `/feedback` and then rerun the lanes so a hidden title drops out. Restore on the hidden-titles panel brings that title back. Save keeps the title on the watchlist without changing the ranked order. Note writes a short reminder for that title. Why opens the same drawer with retrieval rank, ranker score, and the factor list for that one recommendation. Watchlist Similar still opens item-tower neighbors for a saved title.

## Empty and cold-start states

Unknown users skip personal history. With no picks, the history rail explains the cold start, a banner reports the popularity fallback, and both lanes show the same popularity titles. The Cold start panel lets that visitor pick a few catalog titles. Seed recommendations then fills both lanes from item-tower neighbors of those picks. If a genre or year filter removes every unseen title, each lane shows an empty-state panel instead of a blank track.

## Query helpers

The UI reads optional query parameters so a reviewer can open a prepared view: `user_id`, `cold`, `k`, `genre`, `year_min`, `year_max`, `retrieve_k`, `diversify`, `diversity_strength`, `similarity`, `q`, `catalog_genre`, `catalog_year`, `sort`, `similar`, `detail`, and `reason`.
