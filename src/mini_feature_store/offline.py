"""Joins that attach feature rows to label rows to build a training set."""

from __future__ import annotations

import pandas as pd

from .definitions import FEATURE_TIMESTAMP, FeatureView

_ROW = "__row__"


def point_in_time_join(
    labels: pd.DataFrame,
    history: pd.DataFrame,
    view: FeatureView,
    label_timestamp_column: str,
) -> pd.DataFrame:
    """Attach to each label row the newest feature row at or before its timestamp, within `view.ttl`."""
    left = labels.reset_index(drop=True).copy()
    left[_ROW] = range(len(left))
    # merge_asof needs both time columns in the same unit and sorted.
    left[label_timestamp_column] = left[label_timestamp_column].astype("datetime64[ns]")
    left = left.sort_values(label_timestamp_column, kind="stable")

    right = history[[view.entity_key, FEATURE_TIMESTAMP, *view.feature_names]].copy()
    right[FEATURE_TIMESTAMP] = right[FEATURE_TIMESTAMP].astype("datetime64[ns]")
    right = right.sort_values(FEATURE_TIMESTAMP, kind="stable")

    joined = pd.merge_asof(
        left,
        right,
        left_on=label_timestamp_column,
        right_on=FEATURE_TIMESTAMP,
        by=view.entity_key,
        direction="backward",
        tolerance=pd.Timedelta(view.ttl),
        allow_exact_matches=True,
    )
    return joined.sort_values(_ROW).drop(columns=_ROW).reset_index(drop=True)


def naive_latest_join(labels: pd.DataFrame, history: pd.DataFrame, view: FeatureView) -> pd.DataFrame:
    """Leaky join on the entity key only, kept so tests and the example can measure the damage."""
    latest = (
        history.sort_values(FEATURE_TIMESTAMP, kind="stable")
        .groupby(view.entity_key, as_index=False)
        .tail(1)[[view.entity_key, FEATURE_TIMESTAMP, *view.feature_names]]
    )
    return labels.reset_index(drop=True).merge(latest, on=view.entity_key, how="left")
