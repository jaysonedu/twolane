# Design

twolane is a two-stage recommender. Stage one retrieves a candidate set with a two-tower model. Stage two ranks those candidates with extra features. Online serving loads trained artifacts and answers `/recommend`.

## Two-tower objective

Each tower maps an id embedding concatenated with a genre multi-hot vector through a small MLP, then L2-normalizes the output. The user tower sees `user_id` and preferred genres. The item tower sees `item_id` and item genres. Training pairs are positive train interactions (`click = 1` or `rating >= 3.5`). The loss is in-batch sampled softmax on cosine logits with temperature 0.07: the matching item in the batch is the positive, and the other items in the batch are negatives.

## Negative sampling

In-batch negatives keep the CPU run short. With batch size 256 and a 64-item catalog, a batch already covers a large share of the catalog, so extra uniform negatives are unnecessary for this demo. Larger catalogs would add sampled negatives or a mixed negative scheme.

## Candidate generation vs ranking

After training, every item vector is written to a brute-force inner-product index. Retrieval encodes the user and returns the nearest unseen items (40 candidates by default). A gradient-boosted ranker then scores each candidate with tower score, normalized train popularity, and user-item genre overlap. Optional MMR reorders that ranked list so near-duplicate titles do not fill the page. Year and genre filters apply after retrieval. Ranker training uses two label sources: retrieved items that appear in a user's train history, plus the validation holdout item when it is in the candidate list. Test metrics never use test labels during training.

## Split and metrics

Each user's interactions are sorted by timestamp. If the user has at least three events, the last event is test, the previous event is validation, and the rest are train. Users with shorter histories stay in train so every evaluated user has history.

Recall@k is the fraction of held-out items recovered in the top-k list. With one held-out item this is a hit rate. NDCG@k uses binary gains and log2 discount. Coverage@k is the share of the catalog that appears in anyone's top-k list.

The popularity baseline ranks unseen items by train interaction count, with mean rating as a tiny tie-break.

## Catalog

Prepare validates ids, titles, and interaction foreign keys, then writes catalog stats next to the split. Serving can page the catalog by title search, genre, and year so a reviewer can inspect the item table without training a new model.

## Serving

`python -m twolane serve` loads `two_tower.pt`, `item_index.npz`, and `ranker.joblib`. `GET /recommend?user_id=&k=&genre=` retrieves candidates, ranks them, and returns item cards plus the popularity baseline for comparison. An empty genre filter leaves the ranked list unchanged. `GET /users/{id}` returns recent train history and live feedback. `POST /feedback` records like, hide, dislike, or click events; hide and dislike are treated as extra seen items on later requests. `GET /similar?item_id=&k=` searches the item-tower index for neighbors of a catalog title. `GET /explain?user_id=&item_id=` inspects one title with factor scores and candidate-pool membership.

Cosine scores stay in the JSON as `score` or `raw_score`. Display fields `match_score` and `match_percent` map cosine from `[-1, 1]` onto `[0, 1]`. Each card also carries a `why` string built from shared history genres, tower similarity, and popularity, plus a structured `factors` list. Unknown users skip the towers and receive the popularity list, with `cold_start: true` in the payload. Each `/recommend` call records latency; `GET /metrics` reports p50 and p95 over recent requests plus any offline metric files written by `evaluate`. `GET /ready` checks artifacts, `POST /recommend/batch` scores several users, and known-user vectors are cached in process memory. The UI at `/` draws those payloads as two lanes, with a history rail, genre chips, and a similar-items drawer.
