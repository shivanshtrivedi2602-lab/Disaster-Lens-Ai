"""
ml_model.py - Logistic Regression model that predicts the PRIORITY of a disaster area.

Workflow (train once, then reuse):
  load CSV -> split 80/20 (stratified) -> fit scaler on TRAIN only ->
  train Logistic Regression -> evaluate on TEST -> save model, scaler, metrics.

The website never retrains per request: it just loads the saved files.
Run  python ml_model.py  to (re)train manually.
"""
import json
import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import generate_dataset

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE, "disaster_data.csv")
MODEL_PATH = os.path.join(BASE, "saved_model.pkl")
SCALER_PATH = os.path.join(BASE, "scaler.pkl")
METRICS_PATH = os.path.join(BASE, "metrics.json")

FEATURES = ["Population", "Severity", "Rainfall", "Temperature", "Humidity"]
TARGET = "Priority"
LABELS = ["Low", "Medium", "High"]          # fixed display order
RANDOM_STATE = 42

# Allowed input ranges for the prediction form: (min, max, label)
LIMITS = {
    "Population": (1, 1_000_000, "Affected population"),
    "Severity": (1, 3, "Disaster severity"),
    "Rainfall": (0, 1000, "Rainfall (mm)"),
    "Temperature": (-50, 60, "Temperature (°C)"),
    "Humidity": (0, 100, "Humidity (%)"),
}

_cache = {}   # keeps the loaded model in memory after the first load


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_and_save():
    # 1. Load dataset (make it first if the CSV is missing). '#' lines are comments.
    if not os.path.exists(DATA_CSV):
        generate_dataset.save(DATA_CSV)
    df = pd.read_csv(DATA_CSV, comment="#")

    # 2. Separate inputs (X) and target (y)
    X = df[FEATURES]
    y = df[TARGET]

    # 3. 80:20 split. stratify=y keeps the Low/Medium/High mix equal in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    # 4. Scale. fit() on TRAIN only (no data leakage), then transform both.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)          # uses the train mean/std

    # 5. Train multiclass Logistic Regression
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)

    # 6. Evaluate on the unseen test set - every number comes from real predictions
    predictions = model.predict(X_test_scaled)
    report = classification_report(y_test, predictions, labels=LABELS,
                                   output_dict=True, zero_division=0)
    metrics = {
        "total": int(len(df)),
        "train": int(len(X_train)),
        "test": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "labels": LABELS,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=LABELS).tolist(),
        "report": {k: report[k] for k in LABELS + ["macro avg", "weighted avg"]},
        "class_counts_train": {k: int((y_train == k).sum()) for k in LABELS},
        "class_counts_test": {k: int((y_test == k).sum()) for k in LABELS},
        "class_counts_all": {k: int((y == k).sum()) for k in LABELS},
        "feature_ranges": {f: [float(df[f].min()), float(df[f].max())] for f in FEATURES},
        "features": FEATURES,
    }

    # 7. Save everything so the website can just load it
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    _cache.clear()
    return metrics


def ensure_model():
    """Train only if the saved files are missing."""
    if not all(os.path.exists(p) for p in (MODEL_PATH, SCALER_PATH, METRICS_PATH)):
        train_and_save()


# ---------------------------------------------------------------------------
# Loading and predicting
# ---------------------------------------------------------------------------
def load_artifacts():
    if not _cache:
        ensure_model()
        _cache["model"] = joblib.load(MODEL_PATH)
        _cache["scaler"] = joblib.load(SCALER_PATH)
        with open(METRICS_PATH) as f:
            _cache["metrics"] = json.load(f)
    return _cache["model"], _cache["scaler"], _cache["metrics"]


def get_metrics():
    return load_artifacts()[2]


def validate_inputs(form):
    """Turn raw form text into numbers. Returns (values, errors, warnings)."""
    keys = {"Population": "population", "Severity": "severity", "Rainfall": "rainfall",
            "Temperature": "temperature", "Humidity": "humidity"}
    values, errors, warnings = {}, [], []
    ranges = get_metrics()["feature_ranges"]
    for feature, field in keys.items():
        low, high, label = LIMITS[feature]
        raw = (form.get(field) or "").strip()
        if raw == "":
            errors.append(f"{label} is required.")
            continue
        try:
            number = float(raw)
        except ValueError:
            errors.append(f"{label} must be a number.")
            continue
        if number != number or number in (float("inf"), float("-inf")):
            errors.append(f"{label} must be a real number.")
            continue
        if not low <= number <= high:
            errors.append(f"{label} must be between {low:,} and {high:,}.")
            continue
        if feature == "Severity" and number not in (1, 2, 3):
            errors.append("Disaster severity must be 1 (Low), 2 (Medium) or 3 (High).")
            continue
        values[feature] = number
        lo, hi = ranges[feature]
        if not lo <= number <= hi:
            warnings.append(f"{label} is outside the training range ({lo:g} to {hi:g}); "
                            "the prediction may be less reliable.")
    return values, errors, warnings


def predict_priority(values):
    """values: dict with the 5 feature names. Returns label + class probabilities."""
    model, scaler, _ = load_artifacts()
    row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    scaled = scaler.transform(row)                      # same scaling as training
    label = model.predict(scaled)[0]
    probs = dict(zip(model.classes_, model.predict_proba(scaled)[0]))
    return {"label": str(label),
            "probabilities": {k: float(probs[k]) for k in LABELS},
            "confidence": float(probs[label])}


if __name__ == "__main__":
    m = train_and_save()
    print(f"Trained on {m['train']} records, tested on {m['test']}. Accuracy: {m['accuracy']:.2%}")
