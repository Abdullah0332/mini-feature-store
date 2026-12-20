"""Online store: the latest feature row per entity, read by key at serving time."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterable
from datetime import datetime
from typing import Protocol

import pandas as pd

from .definitions import FEATURE_TIMESTAMP, FeatureView

FeatureValues = dict[str, float | None]
StoredRow = tuple[datetime, FeatureValues]


class OnlineStore(Protocol):
    """Serving backend interface; `write` must never replace a row with an older one."""

    def write(self, view_name: str, entity_id: str, feature_timestamp: datetime, values: FeatureValues) -> None: ...

    def read(self, view_name: str, entity_id: str) -> StoredRow | None: ...


class InMemoryOnlineStore:
    """Dictionary-backed store for tests and local runs."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], StoredRow] = {}

    def write(self, view_name: str, entity_id: str, feature_timestamp: datetime, values: FeatureValues) -> None:
        key = (view_name, entity_id)
        current = self._rows.get(key)
        if current is None or feature_timestamp >= current[0]:
            self._rows[key] = (feature_timestamp, dict(values))

    def read(self, view_name: str, entity_id: str) -> StoredRow | None:
        return self._rows.get((view_name, entity_id))


class SqliteOnlineStore:
    """SQLite-backed store. One row per (view, entity)."""

    # Fixed-width UTC-naive format so string comparison in SQL orders by time.
    _TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"

    def __init__(self, path: str = ":memory:") -> None:
        self._connection = sqlite3.connect(path)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS online_features (
                view_name TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                feature_timestamp TEXT NOT NULL,
                feature_values TEXT NOT NULL,
                PRIMARY KEY (view_name, entity_id)
            )
            """
        )
        self._connection.commit()

    def write(self, view_name: str, entity_id: str, feature_timestamp: datetime, values: FeatureValues) -> None:
        self._connection.execute(
            """
            INSERT INTO online_features (view_name, entity_id, feature_timestamp, feature_values)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (view_name, entity_id) DO UPDATE SET
                feature_timestamp = excluded.feature_timestamp,
                feature_values = excluded.feature_values
            WHERE excluded.feature_timestamp >= online_features.feature_timestamp
            """,
            (view_name, entity_id, feature_timestamp.strftime(self._TIME_FORMAT), json.dumps(values)),
        )
        self._connection.commit()

    def read(self, view_name: str, entity_id: str) -> StoredRow | None:
        row = self._connection.execute(
            "SELECT feature_timestamp, feature_values FROM online_features WHERE view_name = ? AND entity_id = ?",
            (view_name, entity_id),
        ).fetchone()
        if row is None:
            return None
        return datetime.strptime(row[0], self._TIME_FORMAT), json.loads(row[1])

    def close(self) -> None:
        self._connection.close()


def materialize(store: OnlineStore, view: FeatureView, history: pd.DataFrame, as_of: pd.Timestamp) -> int:
    """Copy the newest feature row per entity with feature_timestamp <= as_of into the store."""
    visible = history[history[FEATURE_TIMESTAMP] <= pd.Timestamp(as_of)]
    latest = visible.sort_values(FEATURE_TIMESTAMP, kind="stable").groupby(view.entity_key).tail(1)
    for row in latest.to_dict("records"):
        values = {name: _to_json_number(row[name]) for name in view.feature_names}
        store.write(view.name, str(row[view.entity_key]), row[FEATURE_TIMESTAMP].to_pydatetime(), values)
    return len(latest)


def get_online_features(
    store: OnlineStore, view: FeatureView, entity_ids: Iterable[object], now: pd.Timestamp
) -> pd.DataFrame:
    """Read features for a batch of entities; rows older than `view.ttl` come back as NaN."""
    now = pd.Timestamp(now).to_pydatetime()
    records = []
    for entity_id in entity_ids:
        record: dict[str, object] = {view.entity_key: entity_id, FEATURE_TIMESTAMP: pd.NaT}
        record.update({name: math.nan for name in view.feature_names})
        stored = store.read(view.name, str(entity_id))
        if stored is not None:
            feature_timestamp, values = stored
            if now - feature_timestamp <= view.ttl:
                record[FEATURE_TIMESTAMP] = pd.Timestamp(feature_timestamp)
                for name in view.feature_names:
                    value = values.get(name)
                    record[name] = math.nan if value is None else value
        records.append(record)
    frame = pd.DataFrame.from_records(records, columns=[view.entity_key, FEATURE_TIMESTAMP, *view.feature_names])
    frame[FEATURE_TIMESTAMP] = frame[FEATURE_TIMESTAMP].astype("datetime64[ns]")
    return frame


def _to_json_number(value: float) -> float | None:
    """NaN is not valid JSON, so missing values are stored as null."""
    return None if pd.isna(value) else float(value)
