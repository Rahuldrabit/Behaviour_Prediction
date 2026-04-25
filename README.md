# Smart User Behavior Prediction System

> Production-grade ML system for real-time **churn**, **fraud**, and **engagement** prediction with full MLOps lifecycle.

## Architecture

```
Data Ingestion → ETL Pipeline → ML Training → MLflow Registry → FastAPI → Dashboard
     ↑                                              ↓
  Simulator                              Auto-Retrain + Drift Monitor
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate data & run ETL
```bash
python scripts/seed_data.py
```

### 3. Train models
```bash
python scripts/run_pipeline.py --trials 20
```

### 4. Launch API + Dashboard
```bash
python scripts/start_all.py
```

- **Dashboard**: http://localhost:8000/dashboard
- **API Docs**:  http://localhost:8000/docs
- **MLflow UI**: run `mlflow ui` in a separate terminal

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET  | `/health` | System health + model status |
| POST | `/predict` | Real-time single prediction |
| POST | `/predict/batch` | Batch predictions |
| GET  | `/metrics/{model_type}` | Model evaluation metrics |
| GET  | `/predictions/recent` | Latest predictions |
| GET  | `/alerts` | Active drift/perf alerts |
| GET  | `/models` | Model registry info |
| GET  | `/drift/check` | Run live drift detection |
| POST | `/retrain/trigger` | Trigger model retraining |
| POST | `/ingest/event` | Ingest single event |
| POST | `/ingest/batch` | Ingest event batch |
| POST | `/ingest/csv` | Upload CSV file |


## ML Models

| Model | Algorithm | Target | Metric |
|-------|-----------|--------|--------|
| Churn Predictor | XGBoost Classifier | Binary (0/1) | AUC-ROC, F1 |
| Fraud Detector | XGBoost + SMOTE | Binary (0/1) | AUC-ROC, Precision |
| Engagement Scorer | XGBoost Regressor | Score [0,1] | RMSE |

## Configuration

Override via environment variables:

```bash
DATABASE_URL=postgresql+psycopg2://user:pass@localhost/behaviordb
MLFLOW_TRACKING_URI=http://mlflow-server:5000
API_PORT=8080
OPTUNA_TRIALS=50
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Pipeline | Prefect 2.x |
| Database | SQLite / PostgreSQL |
| ML | XGBoost, LightGBM, scikit-learn |
| Tuning | Optuna |
| MLOps | MLflow 2.x |
| API | FastAPI + Uvicorn |
| Dashboard | HTML/CSS/JS + Chart.js |
