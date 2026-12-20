import math
from datetime import datetime

import pandas as pd
import pytest

from mini_feature_store import (
    FEATURE_TIMESTAMP,
    InMemoryOnlineStore,
    SqliteOnlineStore,
    build_feature_history,
    get_online_features,
    materialize,
    point_in_time_join,
)


@pytest.fixture(params=["memory", "sqlite"])
def store(request):
    if request.param == "memory":
        yield InMemoryOnlineStore()
    else:
        sqlite_store = SqliteOnlineStore(":memory:")
        yield sqlite_store
        sqlite_store.close()


def test_read_of_unknown_entity_returns_none(store):
    assert store.read("view", "42") is None


def test_write_then_read_round_trips_values_and_missing(store):
    written_at = datetime(2025, 1, 3, 0, 0, 0, 250000)
    store.write("view", "42", written_at, {"count": 2.0, "mean": None})
    assert store.read("view", "42") == (written_at, {"count": 2.0, "mean": None})


def test_views_and_entities_are_separate_keys(store):
    at = datetime(2025, 1, 3)
    store.write("a", "1", at, {"x": 1.0})
    store.write("b", "1", at, {"x": 2.0})
    store.write("a", "2", at, {"x": 3.0})
    assert store.read("a", "1")[1] == {"x": 1.0}
    assert store.read("b", "1")[1] == {"x": 2.0}
    assert store.read("a", "2")[1] == {"x": 3.0}


def test_older_write_does_not_replace_newer_row(store):
    store.write("view", "1", datetime(2025, 1, 5), {"x": 5.0})
    store.write("view", "1", datetime(2025, 1, 4), {"x": 4.0})
    assert store.read("view", "1") == (datetime(2025, 1, 5), {"x": 5.0})

    store.write("view", "1", datetime(2025, 1, 6), {"x": 6.0})
    assert store.read("view", "1") == (datetime(2025, 1, 6), {"x": 6.0})


def test_sqlite_store_keeps_rows_across_connections(tmp_path):
    path = str(tmp_path / "online.sqlite")
    first = SqliteOnlineStore(path)
    first.write("view", "1", datetime(2025, 1, 5), {"x": 5.0})
    first.close()

    second = SqliteOnlineStore(path)
    assert second.read("view", "1") == (datetime(2025, 1, 5), {"x": 5.0})
    second.close()


def test_materialize_writes_latest_visible_row_per_entity(store, events, view):
    history = build_feature_history(events, view, pd.date_range("2025-01-02", "2025-01-06", freq="D"))

    written = materialize(store, view, history, as_of=pd.Timestamp("2025-01-04 08:00"))

    assert written == 2
    timestamp, values = store.read(view.name, "1")
    assert timestamp == datetime(2025, 1, 4)
    # Jan 4 00:00 looks back to Jan 2 00:00, so only the Jan 2 purchase counts.
    assert values["txn_count_2d"] == 1.0
    assert values["amount_sum_2d"] == 30.0


def test_get_online_features_returns_values_then_expires_them(store, events, view):
    history = build_feature_history(events, view, [pd.Timestamp("2025-01-03")])
    materialize(store, view, history, as_of=pd.Timestamp("2025-01-03"))

    fresh = get_online_features(store, view, [1, 999], now=pd.Timestamp("2025-01-04 00:00"))
    assert fresh["customer_id"].tolist() == [1, 999]
    assert fresh.loc[0, "txn_count_2d"] == 2.0
    assert fresh.loc[0, FEATURE_TIMESTAMP] == pd.Timestamp("2025-01-03")
    assert math.isnan(fresh.loc[1, "txn_count_2d"])

    stale = get_online_features(store, view, [1], now=pd.Timestamp("2025-01-04 00:00:01"))
    assert math.isnan(stale.loc[0, "txn_count_2d"])
    assert pd.isna(stale.loc[0, FEATURE_TIMESTAMP])


def test_online_features_equal_point_in_time_features_at_the_same_moment(store, events, view):
    # Jan 7 12:00 is past the TTL of the newest row, so both paths must report it missing.
    history = build_feature_history(events, view, pd.date_range("2025-01-02", "2025-01-06", freq="D"))
    request_times = pd.to_datetime(
        ["2025-01-02 00:00", "2025-01-03 18:30", "2025-01-05 00:00", "2025-01-06 23:59", "2025-01-07 12:00"]
    )

    for now in request_times:
        materialize(store, view, history, as_of=now)
        online = get_online_features(store, view, [1, 2], now=now)

        labels = pd.DataFrame({"customer_id": [1, 2], "event_timestamp": [now, now]})
        offline = point_in_time_join(labels, history, view, "event_timestamp")

        columns = [FEATURE_TIMESTAMP, *view.feature_names]
        pd.testing.assert_frame_equal(online[columns], offline[columns], check_dtype=False)
