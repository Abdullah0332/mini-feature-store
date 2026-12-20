"""Train one model per join on synthetic data and compare offline AUC with AUC on served features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mini_feature_store import (
    SqliteOnlineStore,
    build_feature_history,
    get_online_features,
    materialize,
    naive_latest_join,
    point_in_time_join,
)

from .features import customer_activity as view
from .synthetic import DAYS, START, generate_transactions

TRAIN_DAYS = 60
# `amount` is part of the request, the other columns come from the feature store.
MODEL_COLUMNS = ["amount", *view.feature_names]


def replay_serving(history: pd.DataFrame, requests: pd.DataFrame) -> pd.DataFrame:
    """Serve `requests` day by day from an online store that is materialized each midnight."""
    store = SqliteOnlineStore(":memory:")
    served = []
    for day, batch in requests.groupby(requests["event_timestamp"].dt.floor("D")):
        materialize(store, view, history, as_of=day)
        # now = last request of the day is the strictest TTL check for the batch.
        features = get_online_features(store, view, batch["customer_id"], now=batch["event_timestamp"].max())
        features.index = batch.index
        served.append(features)
    store.close()
    return pd.concat(served).loc[requests.index]


def to_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Model input. A missing feature (new customer, expired row) becomes 0."""
    return frame[MODEL_COLUMNS].fillna(0.0).to_numpy()


def fit(train: pd.DataFrame):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(to_matrix(train), train["is_chargeback"])


def auc(model, frame: pd.DataFrame) -> float:
    return float(roc_auc_score(frame["is_chargeback"], model.predict_proba(to_matrix(frame))[:, 1]))


def run(n_customers: int = 2000, seed: int = 7) -> dict:
    transactions = generate_transactions(n_customers=n_customers, seed=seed)
    snapshot_times = [START + pd.Timedelta(days=d) for d in range(1, DAYS + 1)]
    history = build_feature_history(transactions, view, snapshot_times)

    pit = point_in_time_join(transactions, history, view, label_timestamp_column="event_timestamp")
    naive = naive_latest_join(transactions, history, view)

    is_train = transactions["event_timestamp"] < START + pd.Timedelta(days=TRAIN_DAYS)
    test_requests = transactions[~is_train]

    served = replay_serving(history, test_requests)
    serving = test_requests.copy()
    serving[view.feature_names] = served[view.feature_names]

    pit_model = fit(pit[is_train])
    naive_model = fit(naive[is_train])

    offline = pit.loc[~is_train, view.feature_names].to_numpy()
    online = serving[view.feature_names].to_numpy()
    mismatches = int((~np.isclose(offline, online, equal_nan=True)).sum())

    return {
        "data": "synthetic",
        "seed": seed,
        "n_customers": n_customers,
        "n_transactions": int(len(transactions)),
        "n_train": int(is_train.sum()),
        "n_test": int((~is_train).sum()),
        "chargeback_rate": round(float(transactions["is_chargeback"].mean()), 4),
        "feature_history_rows": int(len(history)),
        "offline_online_mismatched_values": mismatches,
        "auc": {
            "naive_join_offline_test": round(auc(naive_model, naive[~is_train]), 4),
            "naive_join_served": round(auc(naive_model, serving), 4),
            "point_in_time_offline_test": round(auc(pit_model, pit[~is_train]), 4),
            "point_in_time_served": round(auc(pit_model, serving), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--customers", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results/experiment.json"))
    args = parser.parse_args()

    result = run(n_customers=args.customers, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
