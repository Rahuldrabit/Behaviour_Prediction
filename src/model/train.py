"""
train.py — Train churn, fraud, and engagement models with MLflow tracking.

Workflow:
  1. Load processed feature Parquet
  2. Split train/val/test
  3. Optuna hyperparameter tuning (XGBoost primary, LightGBM alternative)
  4. Log everything to MLflow
  5. Register best model in MLflow Model Registry
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import (
    PROCESSED_DIR, TEST_SIZE, VALIDATION_SIZE,
    OPTUNA_TRIALS, RANDOM_SEED, MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME, MODEL_NAMES,
)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, mean_squared_error,
)
import xgboost as xgb
import lightgbm as lgb
import optuna
import mlflow
import mlflow.xgboost
import mlflow.lightgbm

from src.mlops.tracking import setup_experiment
from src.mlops.registry import register_model
from src.pipeline.feature_engineering import FEATURE_COLUMNS

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")


# ─── Data loader ─────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    path = PROCESSED_DIR / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Features not found at {path}. Run ETL first.")
    return pd.read_parquet(path)


def get_splits(X: pd.DataFrame, y: pd.Series):
    X_tr, X_test, y_tr, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y if y.nunique() == 2 else None
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=VALIDATION_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_SEED
    )
    return X_tr, X_val, X_test, y_tr, y_val, y_test


# ─── Optuna objectives ───────────────────────────────────────────────────────

def _xgb_objective_clf(trial, X_tr, y_tr, X_val, y_val):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 600),
        "max_depth":         trial.suggest_int("max_depth", 3, 9),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "use_label_encoder": False,
        "eval_metric":       "logloss",
        "random_state":      RANDOM_SEED,
        "tree_method":       "hist",
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    preds = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, preds)


def _xgb_objective_reg(trial, X_tr, y_tr, X_val, y_val):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 600),
        "max_depth":        trial.suggest_int("max_depth", 3, 9),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "random_state":     RANDOM_SEED,
        "tree_method":      "hist",
    }
    model = xgb.XGBRegressor(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    preds = model.predict(X_val)
    return -np.sqrt(mean_squared_error(y_val, preds))   # maximise negative RMSE


# ─── Individual trainers ─────────────────────────────────────────────────────

def train_classification_model(
    X_tr, X_val, X_test, y_tr, y_val, y_test,
    model_type: str,
    n_trials: int = OPTUNA_TRIALS,
):
    """Tune + train an XGBoost binary classifier; log to MLflow."""
    setup_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"{model_type}_train") as run:
        logger.info(f"[train] Tuning {model_type} ({n_trials} Optuna trials)…")

        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda t: _xgb_objective_clf(t, X_tr, y_tr, X_val, y_val),
            n_trials=n_trials,
            show_progress_bar=False,
        )

        best_params = study.best_params
        best_params.update({
            "use_label_encoder": False,
            "eval_metric":       "logloss",
            "random_state":      RANDOM_SEED,
            "tree_method":       "hist",
        })

        logger.info(f"[train] Best params: {best_params}")
        mlflow.log_params(best_params)

        # Final model
        model = xgb.XGBClassifier(**best_params)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

        # Metrics
        proba   = model.predict_proba(X_test)[:, 1]
        preds   = (proba >= 0.5).astype(int)
        metrics = {
            "accuracy":  accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall":    recall_score(y_test, preds, zero_division=0),
            "f1":        f1_score(y_test, preds, zero_division=0),
            "roc_auc":   roc_auc_score(y_test, proba),
        }
        mlflow.log_metrics(metrics)
        logger.info(f"[train] {model_type} metrics: {metrics}")

        # Log model
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAMES[model_type],
        )

        return model, metrics, run.info.run_id


def train_regression_model(
    X_tr, X_val, X_test, y_tr, y_val, y_test,
    n_trials: int = OPTUNA_TRIALS,
):
    """Tune + train an XGBoost regressor for engagement scoring."""
    setup_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="engagement_train") as run:
        logger.info(f"[train] Tuning engagement model ({n_trials} Optuna trials)…")

        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda t: _xgb_objective_reg(t, X_tr, y_tr, X_val, y_val),
            n_trials=n_trials,
            show_progress_bar=False,
        )

        best_params = study.best_params
        best_params.update({"random_state": RANDOM_SEED, "tree_method": "hist"})
        mlflow.log_params(best_params)

        model = xgb.XGBRegressor(**best_params)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

        preds = model.predict(X_test)
        rmse  = float(np.sqrt(mean_squared_error(y_test, preds)))
        mlflow.log_metric("rmse", rmse)
        logger.info(f"[train] Engagement RMSE: {rmse:.4f}")

        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAMES["engagement"],
        )

        return model, {"rmse": rmse}, run.info.run_id


# ─── Master trainer ──────────────────────────────────────────────────────────

def train_all(n_trials: int = OPTUNA_TRIALS) -> dict:
    """Train all three models and return a results summary dict."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    df = load_data()
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[available]

    results = {}

    # ── Churn ───────────────────────────────────────────────────────────────
    y = df["is_churn"]
    splits = get_splits(X, y)
    model, metrics, run_id = train_classification_model(*splits, "churn", n_trials)
    results["churn"] = {"metrics": metrics, "run_id": run_id}

    # ── Fraud ────────────────────────────────────────────────────────────────
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=RANDOM_SEED)
        X_tr_r, y_tr_r = sm.fit_resample(splits[0], splits[3])
        fraud_splits = (X_tr_r, splits[1], splits[2], y_tr_r, splits[4], splits[5])
    except ImportError:
        logger.warning("[train] imbalanced-learn not found; training fraud without SMOTE")
        fraud_splits = splits

    y = df["is_fraud"]
    splits_f = get_splits(X, y)
    model, metrics, run_id = train_classification_model(*splits_f, "fraud", n_trials)
    results["fraud"] = {"metrics": metrics, "run_id": run_id}

    # ── Engagement ────────────────────────────────────────────────────────────
    y_eng = df["engagement_score"]
    X_tr, X_val, X_test, y_tr, y_val, y_test = get_splits(X, y_eng)
    model, metrics, run_id = train_regression_model(
        X_tr, X_val, X_test, y_tr, y_val, y_test, n_trials
    )
    results["engagement"] = {"metrics": metrics, "run_id": run_id}

    return results


if __name__ == "__main__":
    import json
    results = train_all(n_trials=10)   # quick run
    print(json.dumps(results, indent=2))
