# Design

twolane is a two-stage recommender. Stage one retrieves a candidate set with a two-tower model. Stage two ranks those candidates with extra features. Online serving loads trained artifacts and answers `/recommend`.

## Two-tower objective

To be written with the model: user tower, item tower, and the training loss (sampled softmax or BPR).

## Negative sampling

To be written: how negatives are drawn during training and why in-batch or uniform sampling is enough at this catalog size.

## Candidate generation vs ranking

To be written: retrieval returns a wider set; the ranker reorders with tower score, popularity, and genre overlap.

## Split and metrics

Each user's interactions are sorted by timestamp. If the user has at least three events, the last event is test, the previous event is validation, and the rest are train. Users with shorter histories stay in train so every evaluated user has history.

Recall@k is the fraction of held-out items recovered in the top-k list. With one held-out item this is a hit rate. NDCG@k uses binary gains and log2 discount. Coverage@k is the share of the catalog that appears in anyone's top-k list.

The popularity baseline ranks unseen items by train interaction count, with mean rating as a tiny tie-break.

## Serving

To be written: artifact layout, cold-start fallback to popularity, and latency measurement on `/recommend`.
