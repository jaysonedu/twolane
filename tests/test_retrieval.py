import numpy as np

from twolane.index import EmbeddingIndex
from twolane.retrieve import retrieve_candidates
from twolane.train import load_trained, train_two_tower


def test_index_excludes_seen_and_returns_k() -> None:
    item_ids = np.array([10, 11, 12, 13], dtype=np.int64)
    embeddings = np.eye(4, dtype=np.float32)
    index = EmbeddingIndex(item_ids, embeddings)
    hits = index.search(np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32), k=2, exclude={10})
    assert [item_id for item_id, _ in hits] == [11, 12]


def test_index_neighbors_exclude_the_query_item() -> None:
    item_ids = np.array([10, 11, 12, 13], dtype=np.int64)
    embeddings = np.eye(4, dtype=np.float32)
    index = EmbeddingIndex(item_ids, embeddings)
    hits = index.neighbors(10, k=2)
    neighbor_ids = [item_id for item_id, _ in hits]
    assert 10 not in neighbor_ids
    assert len(neighbor_ids) == 2


def test_toy_train_and_retrieve(tmp_path) -> None:
    summary = train_two_tower(epochs=1, artifacts_dir=tmp_path)
    assert summary["n_pairs"] > 0
    model, store, index = load_trained(tmp_path)
    user_id = store.user_ids[0]
    seen = {store.item_ids[0], store.item_ids[1]}
    hits = retrieve_candidates(model, store, index, user_id, seen, k=5)
    assert len(hits) == 5
    assert {item_id for item_id, _ in hits}.isdisjoint(seen)
