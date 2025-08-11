import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def make_dataset(n_rows: int, fraud_rate: float, seed: int):
    rng = np.random.default_rng(seed)
    d = 28  # V1..V28

    n_fraud = int(round(n_rows * fraud_rate))
    n_ok = n_rows - n_fraud

    # Legitimate class: standard-ish normal
    X_ok = rng.normal(0, 1.0, size=(n_ok, d))

    # Fraud class: heavier tails + mean shift on first ~10 components
    shift = np.zeros(d)
    shift[:10] = rng.uniform(0.8, 1.6, size=10) * rng.choice([-1, 1], size=10)
    X_fr = rng.normal(0, 1.3, size=(n_fraud, d)) + shift

    # Stack and shuffle
    X = np.vstack([X_ok, X_fr]).astype("float64")
    y = np.hstack([np.zeros(n_ok, dtype=int), np.ones(n_fraud, dtype=int)])

    # Amounts: log-normal; fraud gets a multiplicative bump
    base_amount = rng.lognormal(mean=3.2, sigma=0.9, size=n_rows)
    bump = np.ones(n_rows)
    bump[-n_fraud:] = rng.lognormal(mean=0.7, sigma=0.6, size=n_fraud)
    amount = np.clip(base_amount * bump, 10, 400_000).round(2)

    perm = rng.permutation(n_rows)
    X, y, amount = X[perm], y[perm], amount[perm]

    cols = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "id", np.arange(n_rows, dtype=int))
    df["Amount"] = amount
    df["Class"] = y.astype(int)
    return df

def main():
    p = argparse.ArgumentParser(description="Generate synthetic credit-card dataset like test-1.csv")
    p.add_argument("--rows", type=int, default=5000, help="Number of rows (default: 5000)")
    p.add_argument("--fraud", type=float, default=0.10, help="Fraud rate between 0 and 1 (default: 0.10)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--out", type=str, default="dataset/synthetic_data.csv", help="Output CSV path")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = make_dataset(args.rows, args.fraud, args.seed)
    df.to_csv(out_path, index=False)

    print(f"Saved: {out_path.resolve()}")
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("Fraud rate:", round(100 * df['Class'].mean(), 2), "%")

if __name__ == "__main__":
    main()
