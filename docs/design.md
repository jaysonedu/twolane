# Design

twolane is a two-stage recommender. Stage one retrieves a candidate set with a two-tower model. Stage two ranks those candidates with extra features. Online serving loads trained artifacts and answers `/recommend`.

## Two-tower objective

To be written with the model: user tower, item tower, and the training loss (sampled softmax or BPR).

## Negative sampling

To be written: how negatives are drawn during training and why in-batch or uniform sampling is enough at this catalog size.

## Candidate generation vs ranking

To be written: retrieval returns a wider set; the ranker reorders with tower score, popularity, and genre overlap.

## Split and metrics

To be written: time-based or leave-one-out split, Recall@k, NDCG@k, and coverage.

## Serving

To be written: artifact layout, cold-start fallback to popularity, and latency measurement on `/recommend`.
