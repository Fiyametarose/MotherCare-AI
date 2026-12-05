"""
Deterministic synthetic maternal-vitals generator for prototype testing only.

Risk tiers are derived from generated input features by an illustrative rule.
They are not clinical labels and must not be used to guide care.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd


def generate_maternal_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic inputs first, then derive non-clinical target tiers."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Age": np.clip(rng.normal(29, 7, n_samples), 15, 50).round().astype(int),
            "SystolicBP": np.clip(rng.normal(118, 15, n_samples), 85, 200).round().astype(int),
            "DiastolicBP": np.clip(rng.normal(76, 10, n_samples), 50, 130).round().astype(int),
            "BS": np.clip(rng.normal(7.8, 1.8, n_samples), 3.0, 19.0).round(1),
            "BodyTemp": np.clip(rng.normal(36.8, 0.5, n_samples), 35.0, 40.0).round(1),
            "HeartRate": np.clip(rng.normal(82, 11, n_samples), 40, 160).round().astype(int),
            "Family_Hypertension": rng.binomial(1, 0.25, n_samples),
            "Proteinuria": rng.binomial(1, 0.10, n_samples),
        }
    )

    illustrative_score = (
        np.maximum(df["SystolicBP"] - 120, 0) / 20
        + np.maximum(df["DiastolicBP"] - 80, 0) / 12
        + np.maximum(df["BS"] - 7.5, 0) / 2
        + df["Proteinuria"] * 0.75
        + df["Family_Hypertension"] * 0.3
    )
    df["RiskLevel"] = np.select(
        [illustrative_score >= 2.0, illustrative_score >= 0.75],
        ["high risk", "mid risk"],
        default="low risk",
    )
    return df


def _random_date_between(start_months_ago=6):
    """Return a random date between N months ago and today."""
    total_days = start_months_ago * 30
    offset = int(np.random.default_rng().integers(0, total_days + 1))
    return date.today() - timedelta(days=offset)


def generate_patient_history(
    patient_id: str,
    n_visits: int = 4,
    base_risk: str = "low risk",
) -> list[dict]:
    """Generate a longitudinal visit history for one patient."""
    history = []
    base_systolic = 115 if base_risk == "low risk" else 130 if base_risk == "mid risk" else 148

    visit_dates = sorted(_random_date_between(6) for _ in range(n_visits))
    for i, visit_date in enumerate(visit_dates):
        # Slight upward drift over time
        drift = i * float(np.random.default_rng().uniform(1, 3))
        history.append(
            {
                "patient_id": patient_id,
                "visit_date": visit_date.isoformat(),
                "SystolicBP": int(base_systolic + drift + np.random.normal(0, 4)),
                "DiastolicBP": int((base_systolic * 0.65) + drift * 0.5 + np.random.normal(0, 3)),
                "BS": round(7.5 + i * 0.3 + np.random.normal(0, 0.5), 1),
                "BodyTemp": round(36.8 + np.random.normal(0, 0.3), 1),
                "HeartRate": int(76 + np.random.normal(0, 5)),
                "Weight_kg": round(65 + i * 0.8 + np.random.normal(0, 1.5), 1),
            }
        )
    return sorted(history, key=lambda x: x["visit_date"])


if __name__ == "__main__":
    df = generate_maternal_dataset(1200)
    print(df["RiskLevel"].value_counts())
    print(df.describe().round(2))
