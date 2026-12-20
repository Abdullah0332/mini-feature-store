"""Turn raw events into timestamped feature rows."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .definitions import FEATURE_TIMESTAMP, FeatureView


def compute_snapshot(events: pd.DataFrame, view: FeatureView, as_of: pd.Timestamp) -> pd.DataFrame:
    """Compute every feature of `view` as it was known at `as_of`, one row per entity."""
    as_of = pd.Timestamp(as_of)
    timestamps = events[view.timestamp_column]
    # Strictly before as_of, so a label event at as_of never feeds its own features.
    past = events[timestamps < as_of]

    entities = pd.Index(past[view.entity_key].unique(), name=view.entity_key)
    snapshot = pd.DataFrame(index=entities)

    for aggregation in view.aggregations:
        in_window = past[past[view.timestamp_column] >= as_of - aggregation.window]
        grouped = in_window.groupby(view.entity_key)
        if aggregation.function == "count":
            values = grouped.size()
        else:
            values = grouped[aggregation.column].agg(aggregation.function)
        values = values.reindex(entities).astype("float64")
        if aggregation.function in ("count", "sum"):
            values = values.fillna(0.0)
        snapshot[aggregation.name] = values

    snapshot = snapshot.reset_index()
    snapshot.insert(1, FEATURE_TIMESTAMP, as_of.to_datetime64().astype("datetime64[ns]"))
    return snapshot


def build_feature_history(
    events: pd.DataFrame, view: FeatureView, snapshot_times: Iterable[pd.Timestamp]
) -> pd.DataFrame:
    """Run `compute_snapshot` at each time and stack the results into the offline store table."""
    snapshots = [compute_snapshot(events, view, t) for t in snapshot_times]
    if not snapshots:
        raise ValueError("snapshot_times is empty")
    return pd.concat(snapshots, ignore_index=True)
