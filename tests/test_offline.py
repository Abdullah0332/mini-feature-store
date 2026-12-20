import numpy as np
import pandas as pd

from mini_feature_store import (
    FEATURE_TIMESTAMP,
    build_feature_history,
    naive_latest_join,
    point_in_time_join,
)


def daily_history(events, view):
    return build_feature_history(events, view, pd.date_range("2025-01-02", "2025-01-06", freq="D"))


def labels_at(*rows):
    frame = pd.DataFrame(rows, columns=["customer_id", "event_timestamp"])
    frame["event_timestamp"] = pd.to_datetime(frame["event_timestamp"], format="ISO8601")
    return frame


def test_join_uses_latest_feature_row_at_or_before_the_label(events, view):
    labels = labels_at((1, "2025-01-03 15:00"))
    joined = point_in_time_join(labels, daily_history(events, view), view, "event_timestamp")
    assert joined.loc[0, FEATURE_TIMESTAMP] == pd.Timestamp("2025-01-03")
    assert joined.loc[0, "txn_count_2d"] == 2


def test_feature_row_with_the_same_timestamp_as_the_label_is_used(events, view):
    # A snapshot at t only contains events before t, so it is safe at t.
    labels = labels_at((1, "2025-01-03 00:00"))
    joined = point_in_time_join(labels, daily_history(events, view), view, "event_timestamp")
    assert joined.loc[0, FEATURE_TIMESTAMP] == pd.Timestamp("2025-01-03")


def test_label_before_any_feature_row_gets_missing_features(events, view):
    labels = labels_at((1, "2025-01-01 12:00"), (2, "2025-01-03 12:00"))
    joined = point_in_time_join(labels, daily_history(events, view), view, "event_timestamp")
    assert joined[view.feature_names].isna().all().all()


def test_feature_rows_older_than_ttl_are_not_used(events, view):
    history = build_feature_history(events, view, [pd.Timestamp("2025-01-03")])
    labels = labels_at((1, "2025-01-04 00:00"), (1, "2025-01-04 00:00:01"))
    joined = point_in_time_join(labels, history, view, "event_timestamp")
    assert joined.loc[0, "txn_count_2d"] == 2
    assert pd.isna(joined.loc[1, "txn_count_2d"])


def test_join_keeps_label_order_and_columns(events, view):
    labels = labels_at((1, "2025-01-05 09:00"), (2, "2025-01-04 09:00"), (1, "2025-01-02 09:00"))
    labels["label"] = [1, 0, 1]
    joined = point_in_time_join(labels, daily_history(events, view), view, "event_timestamp")
    assert joined["customer_id"].tolist() == [1, 2, 1]
    assert joined["label"].tolist() == [1, 0, 1]
    assert len(joined) == len(labels)


def test_join_matches_a_brute_force_reference_on_random_data(view):
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2025-01-01")
    events = pd.DataFrame(
        {
            "customer_id": rng.integers(0, 15, size=400),
            "event_timestamp": start + pd.to_timedelta(rng.integers(0, 10 * 86_400, size=400), unit="s"),
            "amount": rng.uniform(1, 100, size=400).round(2),
        }
    )
    history = build_feature_history(events, view, pd.date_range(start, periods=11, freq="D"))
    labels = events[["customer_id", "event_timestamp"]]

    joined = point_in_time_join(labels, history, view, "event_timestamp")

    for index, label in labels.reset_index(drop=True).iterrows():
        candidates = history[
            (history["customer_id"] == label["customer_id"])
            & (history[FEATURE_TIMESTAMP] <= label["event_timestamp"])
            & (history[FEATURE_TIMESTAMP] >= label["event_timestamp"] - view.ttl)
        ]
        actual = joined.loc[index, view.feature_names].to_numpy(dtype=float)
        if candidates.empty:
            assert np.isnan(actual).all()
        else:
            expected = candidates.sort_values(FEATURE_TIMESTAMP).iloc[-1][view.feature_names].to_numpy(dtype=float)
            np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_naive_join_leaks_the_future_into_an_old_label(events, view):
    """A Jan 1 label gets the Jan 6 snapshot, whose features come from the Jan 5 purchase."""
    history = daily_history(events, view)
    labels = labels_at((1, "2025-01-01 10:00"))

    naive = naive_latest_join(labels, history, view)
    correct = point_in_time_join(labels, history, view, "event_timestamp")

    assert naive.loc[0, FEATURE_TIMESTAMP] > labels.loc[0, "event_timestamp"]
    assert naive.loc[0, "txn_count_2d"] == 1
    assert naive.loc[0, "amount_max_2d"] == 100.0

    assert pd.isna(correct.loc[0, "txn_count_2d"])


def test_point_in_time_join_never_returns_a_feature_row_from_the_future(events, view):
    history = daily_history(events, view)
    labels = events[["customer_id", "event_timestamp"]]

    correct = point_in_time_join(labels, history, view, "event_timestamp")
    naive = naive_latest_join(labels, history, view)

    matched = correct[FEATURE_TIMESTAMP].notna()
    assert (correct.loc[matched, FEATURE_TIMESTAMP] <= correct.loc[matched, "event_timestamp"]).all()
    assert (naive[FEATURE_TIMESTAMP] > naive["event_timestamp"]).any()
