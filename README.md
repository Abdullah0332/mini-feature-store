# mini-feature-store

A small feature store in Python (about 300 lines of library code) with a point-in-time join for training sets and an online store for serving. It exists to show one bug and its fix: training/serving skew caused by joining features to labels without respecting time.

A model is trained on a table of labels joined to features. If the join is `labels JOIN features ON customer_id`, a label from January gets the feature values as they stand today. Those values were computed from events that happened after the label, sometimes from the label event itself. The model looks good in offline evaluation and then loses that accuracy in production, because at serving time the future is not available.

## How it works

The project has four parts:

- Feature definitions written in Python (`FeatureView`, `Aggregation`): windowed counts, sums, means and maxima over an event log.
- One transformation that turns events into timestamped feature rows. Training and serving both read its output, so there is no second implementation that can drift.
- A point-in-time join for building training sets, and a deliberately wrong `naive_latest_join` so the difference can be tested and measured.
- An online store interface with two backends, SQLite and an in-memory dictionary, plus `materialize` and `get_online_features` for serving.

```
events (customer_id, event_timestamp, amount, ...)
   |
   |  build_feature_history: compute_snapshot at each snapshot time t,
   |  using only events with timestamp < t
   v
feature history (customer_id, feature_timestamp, features...)   <- offline store
   |                                         |
   | point_in_time_join(labels, history)     | materialize(store, history, as_of)
   | newest row with                         | newest row per customer
   | feature_timestamp <= label time,        | with feature_timestamp <= as_of
   | not older than ttl                      v
   v                                    online store (SQLite / in-memory)
training set                                 |
                                             | get_online_features(ids, now)
                                             | rows older than ttl are missing
                                             v
                                        features for a live request
```

Three rules keep the two paths equal:

1. A snapshot at time `t` uses events strictly before `t`. An event at exactly `t` is not visible, so a label event never feeds its own features.
2. The training join picks the newest feature row at or before the label timestamp. That is the row the online store held at that moment.
3. The TTL is part of the feature view and is applied the same way in both paths: `label time - feature_timestamp <= ttl` offline, `now - feature_timestamp <= ttl` online.

The online stores refuse to replace a row with an older one, so a materialization job that runs late or twice cannot roll features back.

| Path | Contents |
| --- | --- |
| `src/mini_feature_store/definitions.py` | `Aggregation`, `FeatureView`, validation |
| `src/mini_feature_store/transforms.py` | `compute_snapshot`, `build_feature_history` |
| `src/mini_feature_store/offline.py` | `point_in_time_join`, `naive_latest_join` |
| `src/mini_feature_store/online.py` | `OnlineStore` protocol, both backends, `materialize`, `get_online_features` |
| `examples/chargebacks/` | synthetic data generator, feature definitions, experiment script |

A feature view looks like this (`examples/chargebacks/features.py`):

```python
customer_activity = FeatureView(
    name="customer_activity",
    entity_key="customer_id",
    timestamp_column="event_timestamp",
    aggregations=(
        Aggregation(name="txn_count_7d", function="count", window=timedelta(days=7)),
        Aggregation(name="amount_mean_30d", function="mean", column="amount", window=timedelta(days=30)),
        Aggregation(name="chargeback_count_90d", function="sum", column="is_chargeback", window=timedelta(days=90)),
    ),
    ttl=timedelta(days=2),
)
```

## How to run

Python 3.10 or newer. No API keys, no Docker, no network access after installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python -m examples.chargebacks.run_experiment
```

The example trains the same logistic regression twice on synthetic transaction data, once per join, and compares offline AUC with the AUC on features read back from the online store. It prints a JSON result and writes it to `results/experiment.json`. Options: `--customers`, `--seed`, `--output`.

## Tests

```bash
pytest -q
```

39 tests, all passing on Python 3.13.9 with pandas 3.1.2, numpy 2.5.5 and scikit-learn 1.10.0 (macOS). The same 39 tests also pass with pandas 2.3.3 on Python 3.13, with deprecation warnings from pandas about numpy timedelta units.

Tests worth reading first:

- `tests/test_offline.py::test_naive_join_leaks_the_future_into_an_old_label` is the leakage bug on four rows of data. A label from January 1 receives a feature row computed on January 6.
- `tests/test_offline.py::test_join_matches_a_brute_force_reference_on_random_data` checks the `merge_asof` join against a row-by-row loop.
- `tests/test_online.py::test_online_features_equal_point_in_time_features_at_the_same_moment` checks that serving and training return the same row for the same moment, on both backends, including the case where the row has expired.
- `tests/test_leakage_experiment.py` runs the example end to end on 600 synthetic customers.

## Results

All numbers below come from synthetic data generated by `examples/chargebacks/synthetic.py`. They show how the bug behaves in this setup. They are not evidence about real chargeback or fraud data.

Setup (`python -m examples.chargebacks.run_experiment`, seed 7): 2,000 customers, 54,534 transactions over 90 days, 4.73% of them chargebacks. Features are recomputed daily, 168,548 feature rows in total. The first 60 days (36,379 transactions) are the training set, the last 30 days (18,155) the test set. The model is a logistic regression on `amount` plus the three features above. "Served" means the test transactions were replayed day by day against a SQLite online store that was materialized each midnight.

| Training join | AUC, offline test set | AUC, served features |
| --- | --- | --- |
| Naive (latest row per customer) | 0.7819 | 0.6618 |
| Point-in-time | 0.6666 | 0.6666 |

- The naive join reports an offline AUC of 0.78. The same model gets 0.66 on the features it would receive in production. The 0.12 difference comes from `chargeback_count_90d`: with the naive join it counts the chargeback the model is trying to predict.
- The point-in-time join gives the same AUC offline and served, and the script found 0 mismatched feature values between the training join and the online store across the test set. The offline number can be trusted as an estimate of the served one.
- In this run the naive model is only slightly worse than the point-in-time model once deployed (0.6618 against 0.6666). The larger cost here is the wrong offline estimate: a team would ship expecting 0.78.

Seeds 1, 2 and 3 were also run with `--seed`. The naive offline AUC was 0.7518, 0.7533 and 0.7613, and the naive served AUC 0.6393, 0.6412 and 0.6511. Point-in-time offline and served were equal in each run (0.6419, 0.6480, 0.6593).

## Not run yet

- The GitHub Actions workflow in `.github/workflows/tests.yml`, which runs `pytest -q` on Python 3.10 and 3.13. It has been written but never executed, because the repository has not been pushed. It needs a GitHub repository with Actions enabled.
- Python 3.10. The workflow lists it, but the tests were only run locally on 3.13.9. pandas 3 does not support Python 3.10, so that job will install pandas 2.x.
- Any real dataset. Running the experiment on real data needs an event log with trustworthy event timestamps and labels.
- A Redis backend. `OnlineStore` is a two-method protocol that Redis would fit, but no Redis implementation exists in this repository. It would need the `redis` package and a running Redis server.
- Performance measurements. No latency or throughput numbers were taken for either online backend.

## Limitations

- Feature history is built by recomputing every window at every snapshot time. That is simple to reason about and fine for the example (90 snapshots), but the cost grows with snapshots times events.
- Each row has one timestamp. Real pipelines have two: when the event happened and when the row became available. Here a snapshot stamped `t` is assumed to be available at `t`, and a chargeback is assumed to be known at the moment of its transaction. In reality chargebacks arrive weeks later, and a join that ignores that delay leaks in the same way.
- Features are only as fresh as the last snapshot. A transaction at 23:00 sees features from midnight. Training reproduces this staleness correctly, but the store has no streaming or on-request features.
- One entity key per feature view, four aggregation functions, no feature versioning, no registry.
- `SqliteOnlineStore` commits on every write and uses one connection. It is not meant for concurrent writers.
- The offline store is a pandas DataFrame in memory.

## Next steps

- Add a `created_timestamp` column and make the join respect availability time, then model the chargeback reporting delay in the example.
- Incremental feature history: update windows from new events only.
- A Redis backend behind the existing protocol, tested with `fakeredis`.
- Batch reads and writes in the online stores, and latency measurements.
- A second example on a public dataset.

## License

MIT, see `LICENSE`.
