"""
registry.py — MLflow Model Registry helpers.

Stages: None → Staging → Production
"""
import mlflow
from mlflow import MlflowClient
from loguru import logger
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import MLFLOW_TRACKING_URI, MODEL_NAMES
from src.mlops.tracking import setup_experiment


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient()


def register_model(run_id: str, model_type: str, artifact_path: str = "model") -> str:
    """Register a run's model artifact and return the model version."""
    name = MODEL_NAMES[model_type]
    model_uri = f"runs:/{run_id}/{artifact_path}"
    res = mlflow.register_model(model_uri, name)
    logger.info(f"[registry] Registered {name} version={res.version}")
    return res.version


def promote_to_production(model_type: str, version: str):
    """Transition a model version to Production; archive previous."""
    client = _client()
    name = MODEL_NAMES[model_type]

    # Archive existing Production
    for mv in client.get_latest_versions(name, stages=["Production"]):
        client.transition_model_version_stage(
            name=name, version=mv.version, stage="Archived"
        )
        logger.info(f"[registry] Archived {name} v{mv.version}")

    client.transition_model_version_stage(
        name=name, version=version, stage="Production"
    )
    logger.info(f"[registry] {name} v{version} → Production")


def get_production_uri(model_type: str) -> str | None:
    """Return MLflow model URI for the current Production version."""
    client = _client()
    name = MODEL_NAMES.get(model_type)
    if not name:
        return None
    versions = client.get_latest_versions(name, stages=["Production"])
    if not versions:
        # Fall back to latest version of any stage
        versions = client.get_latest_versions(name)
    if not versions:
        return None
    v = versions[0]
    return f"models:/{name}/{v.version}"


def list_model_versions(model_type: str) -> list[dict]:
    """List all registered versions with metadata."""
    client = _client()
    name = MODEL_NAMES.get(model_type, model_type)
    try:
        versions = client.search_model_versions(f"name='{name}'")
        return [
            {
                "version":    v.version,
                "stage":      v.current_stage,
                "run_id":     v.run_id,
                "created_at": v.creation_timestamp,
                "status":     v.status,
            }
            for v in versions
        ]
    except Exception:
        return []
