"""Feature definitions shared by the offline history and the online store."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

AggregationFunction = Literal["count", "sum", "mean", "max"]
_FUNCTIONS = ("count", "sum", "mean", "max")

FEATURE_TIMESTAMP = "feature_timestamp"


@dataclass(frozen=True)
class Aggregation:
    """One feature: `function` of `column` over the last `window` of events."""

    name: str
    function: AggregationFunction
    window: timedelta
    column: str | None = None

    def __post_init__(self) -> None:
        if self.function not in _FUNCTIONS:
            raise ValueError(f"unknown aggregation function: {self.function!r}")
        if self.window <= timedelta(0):
            raise ValueError(f"{self.name}: window must be positive")
        if self.function != "count" and self.column is None:
            raise ValueError(f"{self.name}: {self.function} needs a column")


@dataclass(frozen=True)
class FeatureView:
    """A set of aggregations for one entity; `ttl` is the maximum age of a feature row."""

    name: str
    entity_key: str
    timestamp_column: str
    aggregations: tuple[Aggregation, ...]
    ttl: timedelta

    def __post_init__(self) -> None:
        if not self.aggregations:
            raise ValueError(f"{self.name}: at least one aggregation is required")
        names = [a.name for a in self.aggregations]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.name}: feature names must be unique")
        reserved = {self.entity_key, self.timestamp_column, FEATURE_TIMESTAMP}
        clash = reserved.intersection(names)
        if clash:
            raise ValueError(f"{self.name}: feature names clash with key columns: {sorted(clash)}")
        if self.ttl <= timedelta(0):
            raise ValueError(f"{self.name}: ttl must be positive")

    @property
    def feature_names(self) -> list[str]:
        return [a.name for a in self.aggregations]
