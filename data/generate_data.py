"""
generate_data.py
-----------------
Creates a synthetic UPI transaction dataset for the fraud detection project.

Real UPI transaction logs are not publicly available (banks/NPCI do not release
them), so this script generates realistic synthetic data using the same
features described in the synopsis: transaction amount, time, location,
and frequency. Fraudulent transactions are simulated to look statistically
different from genuine ones (higher amounts, odd hours, new/unusual
locations, and bursts of frequency) — this is the same approach used by
two of the papers cited in the literature survey.

Run:
    python generate_data.py
Output:
    upi_transactions.csv  (in this folder)
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 20000
FRAUD_RATIO = 0.06  # ~6% fraud, realistic class imbalance

CITIES = [
    "Bengaluru", "Mumbai", "Delhi", "Chennai", "Hyderabad",
    "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow",
]

MERCHANT_CATEGORIES = [
    "Grocery", "Electronics", "Food Delivery", "Utility Bill",
    "Peer Transfer", "Shopping", "Travel", "Entertainment",
]


def generate_dataset(n_samples: int = N_SAMPLES, fraud_ratio: float = FRAUD_RATIO,
                      seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * fraud_ratio)
    n_genuine = n_samples - n_fraud

    def genuine_rows(n):
        return pd.DataFrame({
            "amount": rng.gamma(shape=2.0, scale=400, size=n).round(2),
            "hour_of_day": rng.normal(loc=14, scale=4, size=n).clip(0, 23).astype(int),
            "day_of_week": rng.integers(0, 7, size=n),
            "sender_city": rng.choice(CITIES, size=n),
            "receiver_city": rng.choice(CITIES, size=n),
            "txn_count_last_1hr": rng.poisson(lam=0.5, size=n),
            "txn_count_last_24hr": rng.poisson(lam=3, size=n),
            "avg_amount_last_30days": rng.gamma(shape=2.0, scale=380, size=n).round(2),
            "is_new_beneficiary": rng.choice([0, 1], size=n, p=[0.85, 0.15]),
            "device_change_flag": rng.choice([0, 1], size=n, p=[0.95, 0.05]),
            "merchant_category": rng.choice(MERCHANT_CATEGORIES, size=n),
            "is_fraud": 0,
        })

    def fraud_rows(n):
        sender = rng.choice(CITIES, size=n)
        # fraudulent transfers often go to a *different* city than the sender
        receiver = np.array([
            rng.choice([c for c in CITIES if c != s]) for s in sender
        ])
        return pd.DataFrame({
            "amount": rng.gamma(shape=3.0, scale=1500, size=n).round(2),
            "hour_of_day": rng.choice(
                list(range(0, 6)) + list(range(22, 24)), size=n
            ),
            "day_of_week": rng.integers(0, 7, size=n),
            "sender_city": sender,
            "receiver_city": receiver,
            "txn_count_last_1hr": rng.poisson(lam=4, size=n),
            "txn_count_last_24hr": rng.poisson(lam=12, size=n),
            "avg_amount_last_30days": rng.gamma(shape=2.0, scale=380, size=n).round(2),
            "is_new_beneficiary": rng.choice([0, 1], size=n, p=[0.2, 0.8]),
            "device_change_flag": rng.choice([0, 1], size=n, p=[0.4, 0.6]),
            "merchant_category": rng.choice(MERCHANT_CATEGORIES, size=n),
            "is_fraud": 1,
        })

    df = pd.concat([genuine_rows(n_genuine), fraud_rows(n_fraud)], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle
    df.insert(0, "transaction_id", [f"TXN{100000 + i}" for i in range(len(df))])
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "upi_transactions.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df["is_fraud"].value_counts(normalize=True).rename("proportion"))
