"""
config.py — Central configuration for the Behavior Prediction System.
All modules import from here; override via environment variables.
"""
import os
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
MLRUNS_DIR = BASE_DIR / "mlruns"

# Ensure directories exist
for _d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, MLRUNS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ─── Database ────────────────────────────────────────────────────────────────
# Override with DATABASE_URL env var for PostgreSQL:
#   postgresql+psycopg2://user:pass@localhost:5432/behaviordb
DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{BASE_DIR / 'data' / 'behavior.db'}"
)

# ─── MLflow ──────────────────────────────────────────────────────────────────
# Use sqlite to enable Model Registry support locally
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}")
MLFLOW_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "behavior_prediction")

# Model names in the registry
MODEL_NAMES = {
    "churn":      "churn_predictor",
    "fraud":      "fraud_detector",
    "engagement": "engagement_scorer",
}

# ─── Data Simulation ─────────────────────────────────────────────────────────
SIM_NUM_USERS:   int = 10_000
SIM_DAYS:        int = 90       # simulation window in days
SIM_CHURN_RATE:  float = 0.15   # 15 % churners
SIM_FRAUD_RATE:  float = 0.03   # 3 % fraudsters
RANDOM_SEED:     int = 42

# ─── Feature Engineering ────────────────────────────────────────────────────
ROLLING_WINDOWS  = [7, 30]      # days
PSI_THRESHOLD    = 0.2          # Population Stability Index alert threshold
KS_PVALUE_THRESH = 0.05         # KS-test p-value threshold for drift

# ─── ML Training ────────────────────────────────────────────────────────────
TEST_SIZE          = 0.20
VALIDATION_SIZE    = 0.10
OPTUNA_TRIALS      = 30         # hyperparameter tuning trials
MIN_SAMPLES_RETRAIN= 500        # new rows needed to trigger retrain

# ─── API ────────────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_RELOAD = os.getenv("API_RELOAD", "true").lower() == "true"

# Polling interval for auto-retrain check (seconds)
RETRAIN_CHECK_INTERVAL = int(os.getenv("RETRAIN_CHECK_INTERVAL", "3600"))

# ─── Dashboard ───────────────────────────────────────────────────────────────
DASHBOARD_POLL_INTERVAL_MS = 10_000   # 10 s
