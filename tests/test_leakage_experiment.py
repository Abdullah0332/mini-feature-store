import pytest

from examples.chargebacks.run_experiment import run
from examples.chargebacks.synthetic import generate_transactions


@pytest.fixture(scope="module")
def result():
    return run(n_customers=600, seed=11)


def test_synthetic_data_is_reproducible():
    first = generate_transactions(n_customers=50, seed=3)
    second = generate_transactions(n_customers=50, seed=3)
    assert first.equals(second)
    assert first["event_timestamp"].is_monotonic_increasing
    assert set(first["is_chargeback"].unique()) <= {0, 1}


def test_point_in_time_features_match_what_the_online_store_served(result):
    assert result["offline_online_mismatched_values"] == 0
    assert result["auc"]["point_in_time_offline_test"] == result["auc"]["point_in_time_served"]


def test_naive_join_overstates_offline_auc(result):
    auc = result["auc"]
    assert auc["naive_join_offline_test"] - auc["naive_join_served"] > 0.05
    assert auc["naive_join_offline_test"] > auc["point_in_time_offline_test"]
