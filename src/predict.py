"""Load the trained model and make predictions."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.config import project_path
from src.data import FEATURE_COLUMNS

DEFAULT_MODEL_PATH = project_path("models", "latest_model.joblib")


def load_model(model_path: Path | None = None):
    path = model_path or DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Train first with: python -m src.train"
        )
    return joblib.load(path)


def predict_records(records: list[dict], model=None) -> list[int]:
    frame = pd.DataFrame(records)
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    ordered = frame[FEATURE_COLUMNS]
    estimator = model or load_model()
    predictions = estimator.predict(ordered)
    return [int(value) for value in predictions]


def predict_with_probability(records: list[dict], model=None) -> list[dict]:
    """Return prediction plus churn probability for each record."""
    frame = pd.DataFrame(records)
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    ordered = frame[FEATURE_COLUMNS]
    estimator = model or load_model()
    predictions = estimator.predict(ordered)
    probabilities = estimator.predict_proba(ordered)[:, 1]
    return [
        {"prediction": int(label), "churn_probability": round(float(prob), 4)}
        for label, prob in zip(predictions, probabilities)
    ]
