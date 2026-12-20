import math

import pandas as pd
import pytest

from mini_feature_store import FEATURE_TIMESTAMP, build_feature_history, compute_snapshot


def row(snapshot, customer_id):
    return snapshot.set_index("customer_id").loc[customer_id]


def test_snapshot_aggregates_events_inside_the_window(events, view):
    snapshot = compute_snapshot(events, view, pd.Timestamp("2025-01-03"))
    customer = row(snapshot, 1)
    assert customer["txn_count_2d"] == 2
    assert customer["amount_sum_2d"] == 40.0
    assert customer["amount_mean_2d"] == 20.0
    assert customer["amount_max_2d"] == 30.0
    assert (snapshot[FEATURE_TIMESTAMP] == pd.Timestamp("2025-01-03")).all()


def test_event_at_snapshot_time_is_not_visible(events, view):
    at_event = compute_snapshot(events, view, pd.Timestamp("2025-01-03 00:00"))
    assert 2 not in set(at_event["customer_id"])

    just_after = compute_snapshot(events, view, pd.Timestamp("2025-01-03 00:00:01"))
    assert row(just_after, 2)["txn_count_2d"] == 1


def test_event_at_window_start_is_included(events, view):
    # Window is [as_of - 2d, as_of). The Jan 1 10:00 event sits on the lower edge.
    snapshot = compute_snapshot(events, view, pd.Timestamp("2025-01-03 10:00"))
    assert row(snapshot, 1)["txn_count_2d"] == 2

    one_second_later = compute_snapshot(events, view, pd.Timestamp("2025-01-03 10:00:01"))
    assert row(one_second_later, 1)["txn_count_2d"] == 1


def test_entity_with_only_old_events_gets_zero_counts_not_a_missing_row(events, view):
    snapshot = compute_snapshot(events, view, pd.Timestamp("2025-01-05"))
    customer = row(snapshot, 1)
    assert customer["txn_count_2d"] == 0
    assert customer["amount_sum_2d"] == 0
    assert math.isnan(customer["amount_mean_2d"])
    assert math.isnan(customer["amount_max_2d"])


def test_history_has_one_row_per_known_entity_per_snapshot(events, view):
    times = pd.date_range("2025-01-02", "2025-01-06", freq="D")
    history = build_feature_history(events, view, times)
    counts = history.groupby(FEATURE_TIMESTAMP)["customer_id"].nunique()
    # Customer 2 first appears at Jan 3 00:00, so is visible from the Jan 4 snapshot.
    assert counts.tolist() == [1, 1, 2, 2, 2]
    assert not history.duplicated(["customer_id", FEATURE_TIMESTAMP]).any()


def test_history_needs_at_least_one_snapshot_time(events, view):
    with pytest.raises(ValueError):
        build_feature_history(events, view, [])
