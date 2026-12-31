# Design

twolane is a two-stage recommender. Stage one retrieves a candidate set with a two-tower model. Stage two ranks those candidates with extra features. Online serving loads trained artifacts and answers `/recommend`.

## Two-tower objective

Each tower maps an id embedding concatenated with a genre multi-hot vector through a small MLP, then L2-normalizes the output. The user tower sees `user_id` and preferred genres. The item tower sees `item_id` and item genres. Training pairs are positive train interactions (`click = 1` or `rating >= 3.5`). The loss is in-batch sampled softmax on cosine logits with temperature 0.07: the matching item in the batch is the positive, and the other items in the batch are negatives.

## Negative sampling

In-batch negatives keep the CPU run short. With batch size 256 and a 64-item catalog, a batch already covers a large share of the catalog, so extra uniform negatives are unnecessary for this demo. Larger catalogs would add sampled negatives or a mixed negative scheme.

## Candidate generation vs ranking

After training, every item vector is written to a brute-force inner-product index. Retrieval encodes the user and returns the nearest unseen items. The ranker PR reorders a wider candidate set with tower score, popularity, and genre overlap.

## Split and metrics

Each user's interactions are sorted by timestamp. If the user has at least three events, the last event is test, the previous event is validation, and the rest are train. Users with shorter histories stay in train so every evaluated user has history.

Recall@k is the fraction of held-out items recovered in the top-k list. With one held-out item this is a hit rate. NDCG@k uses binary gains and log2 discount. Coverage@k is the share of the catalog that appears in anyone's top-k list.

The popularity baseline ranks unseen items by train interaction count, with mean rating as a tiny tie-break.

## Serving

To be written: artifact layout, cold-start fallback to popularity, and latency measurement on `/recommend`.
