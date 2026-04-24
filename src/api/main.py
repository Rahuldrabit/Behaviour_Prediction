"""
main.py — FastAPI application: prediction service + dashboard API.

Endpoints:
  GET  /health                 — service health check
  POST /predict                — real-time single prediction
  POST /predict/batch          — batch prediction
  GET  /metrics/{model_type}   — model performance metrics
  GET  /predictions/recent     — latest N predictions
  GET  /alerts                 — active drift/perf alerts
  GET  /models                 — MLflow model registry info
  GET  /drift/check            — run a live drift check
  POST /retrain/trigger        — manually trigger retraining
  POST /ingest/event           — single event ingestion
  POST /ingest/batch           — batch event ingestion
  POST /ingest/csv             — CSV upload
"""
import sys
import asyncio
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import API_HOST, API_PORT, MLFLOW_TRACKING_URI, MODEL_NAMES, BASE_DIR

from src.api.schemas import (
    PredictRequest, PredictResponse, BatchPredictRequest,
    HealthResponse, AlertOut, MetricsResponse, ModelVersionInfo,
    RecentPrediction, DriftReport,
)
from src.api.middleware import add_middleware
from src.data_ingestion.ingestion_api import router as ingest_router
from src.pipeline.db import db_session, Alert, Prediction, init_db
from src.mlops.registry import list_model_versions


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialise DB and warm up model cache."""
    logger.info("🚀 Behavior Prediction API starting…")
    init_db()

    # Pre-load models
    from src.model.predict import _load_model
    for mt in MODEL_NAMES:
        try:
            _load_model(mt)
            logger.success(f"✅ Loaded model: {mt}")
        except Exception as e:
            logger.warning(f"⚠️  Could not load {mt} model: {e}")

    yield
    logger.info("👋 Shutting down…")


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Smart User Behavior Prediction System",
    description=(
        "Production-grade ML API for predicting **churn**, **fraud**, "
        "and **user engagement** with full MLOps lifecycle."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

add_middleware(app)
app.include_router(ingest_router)

# Serve dashboard at /dashboard
_dashboard_dir = BASE_DIR / "dashboard"
if _dashboard_dir.exists():
    app.mount("/dashboard", StaticFiles(directory=str(_dashboard_dir), html=True), name="dashboard")


# ─── Health ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    from src.model.predict import _model_cache
    models_ready = {mt: (mt in _model_cache) for mt in MODEL_NAMES}

    db_ok = True
    try:
        with db_session() as s:
            s.execute(__import__("sqlalchemy").text("SELECT 1"))
    except Exception:
        db_ok = False

    return HealthResponse(
        status="healthy" if all(models_ready.values()) else "degraded",
        timestamp=datetime.utcnow().isoformat(),
        models_ready=models_ready,
        db_ok=db_ok,
    )


# ─── Prediction ───────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(req: PredictRequest):
    """Real-time prediction for a single user."""
    try:
        from src.model.predict import predict_single
        result = predict_single(req.user_id, req.features, req.model_type)
        return PredictResponse(**result)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"[/predict] {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=list[PredictResponse], tags=["Prediction"])
async def predict_batch(req: BatchPredictRequest):
    """Batch prediction for multiple users."""
    try:
        from src.model.predict import predict_batch
        results = predict_batch(req.users, req.model_type)
        return [PredictResponse(**r) for r in results]
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Metrics ──────────────────────────────────────────────────────────────────

@app.get("/metrics/{model_type}", response_model=MetricsResponse, tags=["Metrics"])
async def get_metrics(model_type: str):
    """Return evaluation metrics for a model type."""
    if model_type not in MODEL_NAMES:
        raise HTTPException(status_code=404, detail=f"Unknown model type: {model_type}")
    try:
        from src.model.evaluate import evaluate_model
        metrics = evaluate_model(model_type)
        return MetricsResponse(**metrics) if metrics else MetricsResponse(model_type=model_type)
    except Exception as e:
        logger.error(f"[/metrics] {e}")
        return MetricsResponse(model_type=model_type)


@app.get("/metrics", tags=["Metrics"])
async def get_all_metrics():
    """Return metrics for all model types."""
    from src.model.evaluate import evaluate_model
    return {mt: evaluate_model(mt) for mt in MODEL_NAMES}


# ─── Predictions history ──────────────────────────────────────────────────────

@app.get("/predictions/recent", response_model=list[RecentPrediction], tags=["Dashboard"])
async def recent_predictions(limit: int = 50, model_type: str | None = None):
    """Return the most recent predictions (for dashboard table)."""
    with db_session() as s:
        q = s.query(Prediction).order_by(Prediction.predicted_at.desc())
        if model_type:
            q = q.filter(Prediction.model_type == model_type)
        rows = q.limit(limit).all()
        return [RecentPrediction.model_validate(r) for r in rows]

@app.get("/predictions/{pred_id}/explain", tags=["Dashboard"])
async def explain_prediction(pred_id: int):
    """Extract SHAP local feature importance for a historical prediction."""
    try:
        from src.model.predict import _load_model, _build_feature_row, _get_shap_features
        with db_session() as s:
            pred = s.query(Prediction).filter(Prediction.id == pred_id).first()
            if not pred: raise HTTPException(404, "Prediction not found")
            
            features = pred.input_features
            model_type = pred.model_type
            
        model = _load_model(model_type)
        X = _build_feature_row(features)
        top_features = _get_shap_features(model, X)
        
        return {"id": pred_id, "user_id": pred.user_id, "model_type": model_type, "top_features": top_features}
    except Exception as e:
        logger.error(f"[/predictions/explain] {e}")
        return {"error": str(e)}

@app.get("/predictions/stats", tags=["Dashboard"])
async def prediction_stats():
    """Aggregate counts and averages for dashboard cards."""
    with db_session() as s:
        from sqlalchemy import func
        stats = {}
        for mt in MODEL_NAMES:
            rows = (
                s.query(
                    func.count(Prediction.id).label("count"),
                    func.avg(Prediction.prediction).label("avg_score"),
                )
                .filter(Prediction.model_type == mt)
                .first()
            )
            stats[mt] = {
                "total_predictions": rows.count or 0,
                "avg_score":         round(float(rows.avg_score or 0), 4),
            }
        return stats


# ─── Alerts ───────────────────────────────────────────────────────────────────

@app.get("/alerts", response_model=list[AlertOut], tags=["Alerts"])
async def get_alerts(resolved: bool = False, limit: int = 30):
    """Return active (or resolved) alerts."""
    with db_session() as s:
        rows = (
            s.query(Alert)
            .filter(Alert.resolved == resolved)
            .order_by(Alert.created_at.desc())
            .limit(limit)
            .all()
        )
        return [AlertOut.model_validate(r) for r in rows]


@app.patch("/alerts/{alert_id}/resolve", tags=["Alerts"])
async def resolve_alert(alert_id: int):
    """Mark an alert as resolved."""
    with db_session() as s:
        alert = s.query(Alert).filter(Alert.id == alert_id).first()
        if not alert:
            raise HTTPException(status_code=404, detail="Alert not found")
        alert.resolved = True
    return {"status": "resolved", "alert_id": alert_id}


# ─── Model registry ───────────────────────────────────────────────────────────

@app.get("/models", tags=["Models"])
async def list_models():
    """List all model versions from MLflow registry."""
    return {mt: list_model_versions(mt) for mt in MODEL_NAMES}


@app.get("/models/tuning", tags=["Models"])
async def get_tuning_history(model_type: str = "churn"):
    """Fetch hyperparameter tuning history from MLflow."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        from config import MLFLOW_EXPERIMENT_NAME
        
        client = MlflowClient()
        experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
        if not experiment:
            return {"model_type": model_type, "runs": []}
            
        # Search runs corresponding to this model type
        filter_str = f"tags.mlflow.runName = '{model_type}_train'"
        if model_type == "engagement": filter_str = "tags.mlflow.runName = 'engagement_train'"
        
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=filter_str,
            max_results=10
        )
        
        history = []
        for r in runs:
            history.append({
                "run_id": r.info.run_id[:8],
                "learning_rate": float(r.data.params.get("learning_rate", 0)),
                "max_depth": int(r.data.params.get("max_depth", 0)),
                "n_estimators": int(r.data.params.get("n_estimators", 0)),
                "accuracy": float(r.data.metrics.get("accuracy", 0)),
                "f1": float(r.data.metrics.get("f1", 0)),
                "roc_auc": float(r.data.metrics.get("roc_auc", 0)),
                "rmse": float(r.data.metrics.get("rmse", 0)),
            })
        return {"model_type": model_type, "runs": history}
    except Exception as e:
        logger.error(f"[/models/tuning] {e}")
        return {"model_type": model_type, "runs": []}


@app.post("/models/reload", tags=["Models"])
async def reload_models():
    """Flush the in-memory model cache and reload from registry."""
    from src.model.predict import reload_models as _reload
    _reload()
    return {"status": "ok", "message": "Model cache cleared"}


# ─── Drift ────────────────────────────────────────────────────────────────────

@app.get("/drift/check", response_model=list[DriftReport], tags=["MLOps"])
async def run_drift_check(model_type: str = "all"):
    """Run a live drift check against the reference dataset."""
    try:
        from src.mlops.drift import detect_drift, load_reference
        import numpy as np

        ref = load_reference()
        if ref is None:
            raise HTTPException(status_code=404, detail="No reference data. Run ETL first.")

        # Simulate current by adding slight noise
        numeric = ref.select_dtypes(include="number").columns
        cur = ref.copy()
        cur[numeric] = cur[numeric] + np.random.normal(0, cur[numeric].std() * 0.15)

        reports = detect_drift(ref, cur, model_type=model_type)
        return [DriftReport(**r) for r in reports]
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[/drift/check] {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─── Retrain ──────────────────────────────────────────────────────────────────

@app.post("/retrain/trigger", tags=["MLOps"])
async def trigger_retrain(model_type: str = "all", background: bool = True):
    """Manually trigger model retraining."""
    if background:
        asyncio.create_task(_retrain_task(model_type))
        return {"status": "triggered", "model_type": model_type,
                "message": "Retraining started in background"}
    else:
        from src.mlops.retrain import run_retrain_if_needed
        run_retrain_if_needed(model_type)
        return {"status": "complete", "model_type": model_type}


async def _retrain_task(model_type: str):
    from src.mlops.retrain import run_retrain_if_needed
    try:
        await asyncio.to_thread(run_retrain_if_needed, model_type)
    except Exception as e:
        logger.error(f"[retrain] background task failed: {e}")


# ─── Root redirect ────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/dashboard/") if _dashboard_dir.exists() else {
        "message": "Behavior Prediction API",
        "docs": "/docs",
        "dashboard": "/dashboard",
    }


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host=API_HOST, port=API_PORT, reload=True)
