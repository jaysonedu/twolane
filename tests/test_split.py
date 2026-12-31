import pandas as pd

from twolane.split import leave_one_out_by_time, seen_items


def test_leave_one_out_holds_last_two_events() -> None:
    interactions = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 2, 2, 2],
            "item_id": [10, 11, 12, 13, 20, 21, 22],
            "timestamp": [1, 2, 3, 4, 5, 6, 7],
            "rating": [4, 5, 3, 4, 2, 5, 4],
            "click": [1, 1, 1, 1, 0, 1, 1],
        }
    )
    split = leave_one_out_by_time(interactions)
    assert split.train["item_id"].tolist() == [10, 11, 20]
    assert split.val["item_id"].tolist() == [12, 21]
    assert split.test["item_id"].tolist() == [13, 22]
    assert split.strategy == "leave-one-out-by-time"


def test_short_history_stays_in_train() -> None:
    interactions = pd.DataFrame(
        {
            "user_id": [9, 9],
            "item_id": [1, 2],
            "timestamp": [1, 2],
            "rating": [3, 4],
            "click": [1, 1],
        }
    )
    split = leave_one_out_by_time(interactions, min_user_interactions=3)
    assert len(split.train) == 2
    assert split.val.empty
    assert split.test.empty


def test_seen_items_groups_by_user() -> None:
    frame = pd.DataFrame({"user_id": [1, 1, 2], "item_id": [5, 6, 5]})
    seen = seen_items(frame)
    assert seen[1] == {5, 6}
    assert seen[2] == {5}
