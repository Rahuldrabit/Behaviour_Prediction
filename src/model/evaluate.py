"""
evaluate.py — Model evaluation metrics and reporting.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import PROCESSED_DIR, MLFLOW_TRACKING_URI, MODEL_NAMES, TEST_SIZE, RANDOM_SEED
from src.pipeline.feature_engineering import FEATURE_COLUMNS

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, mean_squared_error,
)
import mlflow


def evaluate_model(model_type: str) -> dict:
    """Load production model, evaluate on held-out test split, return metrics dict."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    path = PROCESSED_DIR / "features.parquet"
    if not path.exists():
        return {}

    df = pd.read_parquet(path)
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[available]

    if model_type in ("churn", "fraud"):
        y = df[f"is_{model_type}"]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
        )
        from src.model.predict import _load_model, _build_feature_row
        model = _load_model(model_type)
        preds_raw = model.predict(X_test)
        preds = (np.array(preds_raw) >= 0.5).astype(int)

        return {
            "model_type": model_type,
            "accuracy":   round(accuracy_score(y_test, preds), 4),
            "precision":  round(precision_score(y_test, preds, zero_division=0), 4),
            "recall":     round(recall_score(y_test, preds, zero_division=0), 4),
            "f1":         round(f1_score(y_test, preds, zero_division=0), 4),
            "roc_auc":    round(roc_auc_score(y_test, preds_raw), 4),
            "n_samples":  len(y_test),
        }

    elif model_type == "engagement":
        y = df["engagement_score"]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
        )
        from src.model.predict import _load_model
        model = _load_model(model_type)
        preds = model.predict(X_test)
        rmse  = float(np.sqrt(mean_squared_error(y_test, preds)))
        return {
            "model_type": model_type,
            "rmse":       round(rmse, 4),
            "n_samples":  len(y_test),
        }

    return {}
