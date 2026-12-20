"""Synthetic card transactions with chargeback labels from a seeded generator; not real payment data."""

from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01")
DAYS = 90


def generate_transactions(n_customers: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Return one row per transaction: customer_id, event_timestamp, amount, is_chargeback."""
    rng = np.random.default_rng(seed)

    risk = rng.beta(1.0, 6.0, size=n_customers)
    transactions_per_day = rng.gamma(shape=2.0, scale=0.15, size=n_customers)
    counts = rng.poisson(transactions_per_day * DAYS)

    customer_id = np.repeat(np.arange(n_customers), counts)
    total = int(counts.sum())
    seconds = rng.uniform(0, DAYS * 86_400, size=total)
    log_amount = rng.normal(loc=3.5, scale=0.8, size=total)

    logit = -4.0 + 5.0 * risk[customer_id] + 0.5 * (log_amount - 3.5)
    is_chargeback = rng.random(total) < 1.0 / (1.0 + np.exp(-logit))

    frame = pd.DataFrame(
        {
            "customer_id": customer_id,
            "event_timestamp": START + pd.to_timedelta(np.floor(seconds), unit="s"),
            "amount": np.round(np.exp(log_amount), 2),
            "is_chargeback": is_chargeback.astype(int),
        }
    )
    frame["event_timestamp"] = frame["event_timestamp"].astype("datetime64[ns]")
    return frame.sort_values("event_timestamp", kind="stable").reset_index(drop=True)
