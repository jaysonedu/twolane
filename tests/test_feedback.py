import pytest

from twolane.feedback import FeedbackStore


def test_feedback_store_records_and_blocks_latest_hide(tmp_path) -> None:
    store = FeedbackStore(tmp_path / "feedback.jsonl")
    store.record(1, 10, "like", timestamp=1)
    store.record(1, 11, "hide", timestamp=2)
    store.record(1, 11, "like", timestamp=3)
    store.record(1, 12, "dislike", timestamp=4)
    assert store.blocked_items(1) == {12}
    assert store.liked_items(1) == {10, 11}
    history = store.for_user(1)
    assert history[0]["item_id"] == 12
    reloaded = FeedbackStore(tmp_path / "feedback.jsonl")
    assert reloaded.blocked_items(1) == {12}


def test_feedback_store_rejects_unknown_events(tmp_path) -> None:
    store = FeedbackStore(tmp_path / "feedback.jsonl")
    with pytest.raises(ValueError, match="unknown feedback event"):
        store.record(1, 10, "share")
