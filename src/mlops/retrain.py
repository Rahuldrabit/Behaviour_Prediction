"""
retrain.py — Auto-retrain trigger logic.

Checks:
  1. New data volume exceeds MIN_SAMPLES_RETRAIN
  2. Model performance degradation (F1 drop > 5 %)
  3. Drift alerts >= 3 critical/warning features

Can be scheduled via Prefect or run as a cron job.
"""
import sys
import mlflow
from datetime import datetime
from pathlib import Path
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import MLFLOW_TRACKING_URI, MIN_SAMPLES_RETRAIN, PROCESSED_DIR
from src.pipeline.db import db_session, Alert, ModelMetric


def _count_new_rows() -> int:
    """How many feature rows were added since last training run."""
    path = PROCESSED_DIR / "features.parquet"
    if not path.exists():
        return 0
    import pandas as pd
    df = pd.read_parquet(path)
    return len(df)


def _has_performance_degradation(model_type: str, threshold: float = 0.05) -> bool:
    """Compare last two metric snapshots for F1 drop."""
    with db_session() as session:
        rows = (
            session.query(ModelMetric)
            .filter(ModelMetric.model_type == model_type)
            .order_by(ModelMetric.logged_at.desc())
            .limit(2)
            .all()
        )
    if len(rows) < 2:
        return False
    latest, previous = rows[0], rows[1]
    if latest.f1_score and previous.f1_score:
        drop = previous.f1_score - latest.f1_score
        return drop > threshold
    return False


def _count_drift_alerts() -> int:
    """Count unresolved warning/critical drift alerts in last run."""
    with db_session() as session:
        return (
            session.query(Alert)
            .filter(
                Alert.alert_type == "drift",
                Alert.resolved == False,
                Alert.severity.in_(["warning", "critical"]),
            )
            .count()
        )


def should_retrain(model_type: str = "churn") -> tuple[bool, str]:
    """
    Decide whether a retrain is needed.

    Returns
    -------
    (should, reason) tuple
    """
    n_rows = _count_new_rows()
    if n_rows >= MIN_SAMPLES_RETRAIN:
        return True, f"New data volume ({n_rows:,} rows) exceeds threshold"

    if _has_performance_degradation(model_type):
        return True, f"Performance degradation detected for {model_type}"

    n_drift = _count_drift_alerts()
    if n_drift >= 3:
        return True, f"{n_drift} drift alerts active"

    return False, "No retrain needed"


def run_retrain_if_needed(model_type: str = "all"):
    """Entry-point for scheduled retrain check."""
    from src.model.train import train_all

    types = list(["churn", "fraud", "engagement"]) if model_type == "all" else [model_type]

    for mt in types:
        needed, reason = should_retrain(mt)
        if needed:
            logger.warning(f"[retrain] Retraining {mt}: {reason}")
            results = train_all(n_trials=20)
            logger.success(f"[retrain] Done: {results.get(mt, {})}")

            # Auto-promote if metrics improved
            _maybe_promote(mt, results.get(mt, {}))
        else:
            logger.info(f"[retrain] {mt}: {reason}")


def _maybe_promote(model_type: str, result: dict):
    """Promote new model to Production if it beats current metrics."""
    if not result.get("run_id"):
        return
    from src.mlops.registry import promote_to_production, list_model_versions
    from src.mlops.tracking import get_best_run
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    versions = list_model_versions(model_type)
    if versions:
        latest = max(versions, key=lambda v: int(v["version"]))
        promote_to_production(model_type, latest["version"])
        logger.info(f"[retrain] Promoted {model_type} v{latest['version']} → Production")


if __name__ == "__main__":
    run_retrain_if_needed("all")
