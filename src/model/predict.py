"""
predict.py — Inference logic. Loads production models from MLflow and runs predictions.
"""
import sys
import mlflow
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import MLFLOW_TRACKING_URI, MODEL_NAMES
from src.mlops.registry import get_production_uri
from src.pipeline.feature_engineering import FEATURE_COLUMNS
from src.pipeline.db import db_session, Prediction


# ─── Model cache (loaded once on first predict) ───────────────────────────────
_model_cache: dict[str, object] = {}


def _load_model(model_type: str):
    if model_type in _model_cache:
        return _model_cache[model_type]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    uri = get_production_uri(model_type)

    if uri is None:
        logger.warning(f"[predict] No production model for '{model_type}'. Trying latest.")
        from mlflow import MlflowClient
        client = MlflowClient()
        name = MODEL_NAMES.get(model_type)
        if name:
            versions = client.get_latest_versions(name)
            if versions:
                uri = f"models:/{name}/{versions[-1].version}"

    if uri is None:
        raise RuntimeError(f"No model found for '{model_type}'. Train first.")

    logger.info(f"[predict] Loading {model_type} from {uri}")
    model = mlflow.pyfunc.load_model(uri)
    _model_cache[model_type] = model
    return model


def _get_model_version(model_type: str) -> str:
    try:
        from mlflow import MlflowClient
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = MlflowClient()
        name = MODEL_NAMES.get(model_type, "")
        versions = client.get_latest_versions(name, stages=["Production"])
        if not versions:
            versions = client.get_latest_versions(name)
        return versions[-1].version if versions else "unknown"
    except Exception:
        return "unknown"


def _build_feature_row(features: dict) -> pd.DataFrame:
    """Align incoming dict to the expected FEATURE_COLUMNS order."""
    row = {col: features.get(col, 0.0) for col in FEATURE_COLUMNS}
    return pd.DataFrame([row])


def _get_shap_features(model, X_df: pd.DataFrame) -> dict:
    try:
        import shap
        # Extract native XGBoost model from MLflow pyfunc wrapper
        inner = getattr(model, "_model_impl", None)
        if not inner: return {}
        xgb_model = getattr(inner, "python_model", getattr(inner, "xgb_model", None))
        if not xgb_model: return {}

        explainer = shap.TreeExplainer(xgb_model)
        shap_vals = explainer.shap_values(X_df)
        
        # Handle different SHAP return shapes for XGBoost (classifier vs regressor)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        if len(shap_vals.shape) == 3:
            shap_vals = shap_vals[:, :, 1]
            
        vals = shap_vals[0]
        cols = X_df.columns
        
        # Map feature names to SHAP values, sort by absolute magnitude
        importance = {cols[i]: float(vals[i]) for i in range(len(cols))}
        top_3 = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
        return dict(top_3)
    except Exception as e:
        logger.warning(f"SHAP explanation bypassed: {e}")
        return {}


def predict_single(user_id: int, features: dict, model_type: str = "churn") -> dict:
    """
    Run prediction for one user.
    """
    model   = _load_model(model_type)
    X       = _build_feature_row(features)
    version = _get_model_version(model_type)

    raw = model.predict(X)
    val = float(raw[0])

    if model_type in ("churn", "fraud"):
        try:
            proba = model.predict(X)
            inner = model._model_impl.python_model if hasattr(model, "_model_impl") else None
        except Exception:
            pass

        confidence = round(abs(val - 0.5) * 2, 4)
        label = "HIGH RISK" if val >= 0.5 else "LOW RISK"
    else:
        confidence = round(min(val, 1.0), 4)
        label = "HIGH" if val >= 0.66 else ("MEDIUM" if val >= 0.33 else "LOW")

    # Generate Explainability
    top_features = _get_shap_features(model, X)

    result = {
        "user_id":       user_id,
        "model_type":    model_type,
        "model_version": version,
        "prediction":    round(val, 4),
        "label":         label,
        "confidence":    confidence,
        "predicted_at":  datetime.utcnow().isoformat(),
        "top_features":  top_features,
    }

    # Persist
    _persist_prediction(result, features)
    return result


def predict_batch(user_features: list[dict], model_type: str = "churn") -> list[dict]:
    """Run prediction for a list of {user_id, features} dicts."""
    return [
        predict_single(item["user_id"], item.get("features", {}), model_type)
        for item in user_features
    ]


def _persist_prediction(result: dict, input_features: dict):
    with db_session() as session:
        session.add(Prediction(
            user_id       = result["user_id"],
            model_type    = result["model_type"],
            model_version = result["model_version"],
            prediction    = result["prediction"],
            label         = result["label"],
            confidence    = result["confidence"],
            input_features= input_features,
        ))


def reload_models():
    """Flush model cache to force re-load from registry."""
    global _model_cache
    _model_cache = {}
    logger.info("[predict] Model cache cleared — will reload on next call")
