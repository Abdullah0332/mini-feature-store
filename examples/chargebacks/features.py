from datetime import timedelta

from mini_feature_store import Aggregation, FeatureView

customer_activity = FeatureView(
    name="customer_activity",
    entity_key="customer_id",
    timestamp_column="event_timestamp",
    aggregations=(
        Aggregation(name="txn_count_7d", function="count", window=timedelta(days=7)),
        Aggregation(name="amount_mean_30d", function="mean", column="amount", window=timedelta(days=30)),
        Aggregation(name="chargeback_count_90d", function="sum", column="is_chargeback", window=timedelta(days=90)),
    ),
    # Snapshots are daily; two days lets one batch run fail before features go missing.
    ttl=timedelta(days=2),
)
