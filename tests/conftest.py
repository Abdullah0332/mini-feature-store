from datetime import timedelta

import pandas as pd
import pytest

from mini_feature_store import Aggregation, FeatureView


@pytest.fixture
def view() -> FeatureView:
    return FeatureView(
        name="customer_activity",
        entity_key="customer_id",
        timestamp_column="event_timestamp",
        aggregations=(
            Aggregation(name="txn_count_2d", function="count", window=timedelta(days=2)),
            Aggregation(name="amount_sum_2d", function="sum", column="amount", window=timedelta(days=2)),
            Aggregation(name="amount_mean_2d", function="mean", column="amount", window=timedelta(days=2)),
            Aggregation(name="amount_max_2d", function="max", column="amount", window=timedelta(days=2)),
        ),
        ttl=timedelta(days=1),
    )


@pytest.fixture
def events() -> pd.DataFrame:
    """Customer 1 buys on Jan 1, 2 and 5. Customer 2 buys once on Jan 3."""
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 1],
            "event_timestamp": pd.to_datetime(
                ["2025-01-01 10:00", "2025-01-02 10:00", "2025-01-03 00:00", "2025-01-05 12:00"]
            ),
            "amount": [10.0, 30.0, 5.0, 100.0],
        }
    )
