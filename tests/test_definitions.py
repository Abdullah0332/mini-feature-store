from datetime import timedelta

import pytest

from mini_feature_store import Aggregation, FeatureView

DAY = timedelta(days=1)


def make_view(**overrides):
    arguments = dict(
        name="v",
        entity_key="customer_id",
        timestamp_column="event_timestamp",
        aggregations=(Aggregation(name="n", function="count", window=DAY),),
        ttl=DAY,
    )
    arguments.update(overrides)
    return FeatureView(**arguments)


def test_feature_names_follow_definition_order():
    view = make_view(
        aggregations=(
            Aggregation(name="b", function="count", window=DAY),
            Aggregation(name="a", function="sum", column="amount", window=DAY),
        )
    )
    assert view.feature_names == ["b", "a"]


def test_aggregation_other_than_count_needs_a_column():
    with pytest.raises(ValueError, match="needs a column"):
        Aggregation(name="total", function="sum", window=DAY)


def test_unknown_function_is_rejected():
    with pytest.raises(ValueError, match="unknown aggregation"):
        Aggregation(name="x", function="median", column="amount", window=DAY)


def test_window_must_be_positive():
    with pytest.raises(ValueError, match="window"):
        Aggregation(name="x", function="count", window=timedelta(0))


def test_duplicate_feature_names_are_rejected():
    duplicate = Aggregation(name="n", function="count", window=DAY)
    with pytest.raises(ValueError, match="unique"):
        make_view(aggregations=(duplicate, duplicate))


def test_feature_name_cannot_shadow_a_key_column():
    with pytest.raises(ValueError, match="clash"):
        make_view(aggregations=(Aggregation(name="customer_id", function="count", window=DAY),))


def test_view_needs_aggregations_and_positive_ttl():
    with pytest.raises(ValueError, match="at least one"):
        make_view(aggregations=())
    with pytest.raises(ValueError, match="ttl"):
        make_view(ttl=timedelta(0))
