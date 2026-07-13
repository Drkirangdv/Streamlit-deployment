import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def generate_customer_churn_data(rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=rows,
        p=[0.56, 0.25, 0.19],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=rows,
        p=[0.48, 0.39, 0.13],
    )
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        size=rows,
        p=[0.36, 0.24, 0.22, 0.18],
    )

    tenure = rng.integers(1, 73, size=rows)
    senior_citizen = rng.binomial(1, 0.17, size=rows)
    partner = rng.choice(["Yes", "No"], size=rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=rows, p=[0.31, 0.69])
    online_security = rng.choice(["Yes", "No"], size=rows, p=[0.38, 0.62])
    tech_support = rng.choice(["Yes", "No"], size=rows, p=[0.34, 0.66])

    base_charge = rng.normal(62, 18, size=rows)
    fiber_uplift = np.where(internet_service == "Fiber optic", 24, 0)
    no_internet_discount = np.where(internet_service == "No", -28, 0)
    support_uplift = np.where(tech_support == "Yes", 8, 0)
    security_uplift = np.where(online_security == "Yes", 7, 0)
    monthly_charges = np.clip(
        base_charge + fiber_uplift + no_internet_discount + support_uplift + security_uplift,
        18,
        125,
    ).round(2)
    total_charges = np.clip(monthly_charges * tenure + rng.normal(0, 180, size=rows), 20, None).round(2)

    churn_score = (
        -1.25
        + 1.05 * (contract_type == "Month-to-month")
        - 0.85 * (contract_type == "Two year")
        + 0.75 * (payment_method == "Electronic check")
        + 0.55 * (internet_service == "Fiber optic")
        - 0.035 * tenure
        + 0.018 * (monthly_charges - 65)
        + 0.34 * senior_citizen
        - 0.42 * (partner == "Yes")
        - 0.36 * (dependents == "Yes")
        - 0.52 * (online_security == "Yes")
        - 0.48 * (tech_support == "Yes")
    )
    churn_probability = sigmoid(churn_score)
    churn = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "online_security": online_security,
            "tech_support": tech_support,
            "churn": churn,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic customer churn dataset.")
    parser.add_argument("--rows", type=int, default=2000, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output", default="data/customer_churn_sample.csv", help="Output CSV path.")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = generate_customer_churn_data(rows=args.rows, seed=args.seed)
    data.to_csv(output_path, index=False)
    print(f"Wrote {len(data):,} rows to {output_path}")


if __name__ == "__main__":
    main()
