"""
generate_dataset.py - creates disaster_data.csv (SYNTHETIC data, not real records).

Run once:  python generate_dataset.py
A fixed random seed means you get the SAME file every time.

How the labels are made (so the data is logically consistent):
  1. Each record gets a "risk score" that goes UP with severity, population,
     rainfall and humidity, plus a small effect of extreme temperature.
  2. A little random noise is added so the data is not perfectly separable
     (real data is never perfect).
  3. The records are split into three equal-sized groups by risk:
     lowest third = Low, middle third = Medium, highest third = High.
"""
import numpy as np
import pandas as pd

SEED = 42
N_RECORDS = 800
OUTPUT_FILE = "disaster_data.csv"


def generate(n=N_RECORDS, seed=SEED):
    rng = np.random.default_rng(seed)          # fixed seed -> reproducible

    severity = rng.choice([1, 2, 3], size=n, p=[0.35, 0.35, 0.30])
    population = rng.integers(500, 30001, size=n)
    # Worse disasters tend to come with more rain
    rainfall = np.clip(rng.normal(25 + 25 * severity, 25, size=n), 0, 250).round(1)
    temperature = np.clip(rng.normal(28, 7, size=n), 5, 48).round(1)
    humidity = np.clip(rng.normal(50 + 0.12 * rainfall, 12, size=n), 20, 100).round(1)

    # Risk score between roughly 0 and 1 (weights sum to 1)
    risk = (0.40 * (severity - 1) / 2
            + 0.30 * population / 30000
            + 0.15 * rainfall / 250
            + 0.07 * humidity / 100
            + 0.08 * np.minimum(np.abs(temperature - 25) / 20, 1)
            + rng.normal(0, 0.06, size=n))     # noise

    low_cut, high_cut = np.quantile(risk, [1 / 3, 2 / 3])
    priority = np.where(risk < low_cut, "Low", np.where(risk < high_cut, "Medium", "High"))

    return pd.DataFrame({
        "Population": population,
        "Severity": severity,
        "Rainfall": rainfall,
        "Temperature": temperature,
        "Humidity": humidity,
        "Priority": priority,
    })


def save(path=OUTPUT_FILE):
    df = generate()
    with open(path, "w", newline="") as f:
        f.write("# SYNTHETIC DATASET - artificially generated for academic demonstration. NOT real disaster records.\n")
        df.to_csv(f, index=False)
    return df


if __name__ == "__main__":
    data = save()
    print(f"Saved {len(data)} synthetic records to {OUTPUT_FILE}")
    print(data["Priority"].value_counts())
