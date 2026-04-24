"""
tracking.py — MLflow experiment and run helpers.
"""
import mlflow
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME


def setup_experiment(name: str = MLFLOW_EXPERIMENT_NAME) -> str:
    """Ensure the MLflow experiment exists; return experiment ID."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(name)
    return exp_id


def get_best_run(model_type: str, metric: str = "roc_auc") -> dict | None:
    """Return the run dict with the highest `metric` for this model type."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    setup_experiment()
    runs = mlflow.search_runs(
        filter_string=f"tags.mlflow.runName LIKE '{model_type}%'",
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    if runs.empty:
        return None
    return runs.iloc[0].to_dict()
