"""
etl_flow.py — Prefect ETL pipeline: Extract → Transform → Load.

Run directly:
    python src/pipeline/etl_flow.py

Or via Prefect:
    prefect deploy  (see Prefect docs)
"""
import sys
from pathlib import Path
import pandas as pd
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import RAW_DIR, PROCESSED_DIR

try:
    from prefect import flow, task
    HAS_PREFECT = True
except ImportError:          # graceful fallback if Prefect not installed yet
    def flow(fn=None, **kw):
        return fn if fn else lambda f: f
    def task(fn=None, **kw):
        return fn if fn else lambda f: f
    HAS_PREFECT = False

from src.pipeline.feature_engineering import build_features
from src.pipeline.db import db_session, UserFeature, init_db


# ─── Tasks ───────────────────────────────────────────────────────────────────

@task(name="extract-raw-logs", retries=2)
def extract(path: Path = RAW_DIR / "user_logs.parquet") -> pd.DataFrame:
    """Read raw Parquet file from disk."""
    logger.info(f"[ETL] Extracting from {path}")
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Run scripts/seed_data.py first."
        )
    df = pd.read_parquet(path)
    logger.info(f"[ETL] Loaded {len(df):,} rows, {df['user_id'].nunique():,} users")
    return df


@task(name="transform-features")
def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Clean + engineer features."""
    logger.info("[ETL] Running feature engineering…")

    # Basic cleaning
    df = df.dropna(subset=["user_id", "date"])
    df = df[df["session_duration_min"] >= 0]
    df = df[df["purchase_amount"] >= 0]

    feat_df = build_features(df)
    logger.info(f"[ETL] Feature matrix: {feat_df.shape}")
    return feat_df


@task(name="load-to-db")
def load(feat_df: pd.DataFrame) -> int:
    """Upsert feature rows into the DB."""
    logger.info("[ETL] Loading features into database…")
    init_db()

    rows_written = 0
    with db_session() as session:
        for _, row in feat_df.iterrows():
            record = UserFeature(
                user_id              = int(row["user_id"]),
                recency_days         = row.get("recency_days"),
                frequency_30d        = row.get("frequency_30d"),
                monetary_30d         = row.get("monetary_30d"),
                avg_session_dur      = row.get("avg_session_dur"),
                session_trend        = row.get("session_trend"),
                avg_pages            = row.get("avg_pages"),
                avg_clicks           = row.get("avg_clicks"),
                engagement_score     = row.get("engagement_score"),
                support_tickets_30d  = row.get("support_tickets_30d"),
                payment_failures_30d = row.get("payment_failures_30d"),
                anomaly_score        = row.get("anomaly_score"),
                logins_7d            = row.get("logins_7d"),
                logins_30d           = row.get("logins_30d"),
                purchases_7d         = row.get("purchases_7d"),
                purchases_30d        = row.get("purchases_30d"),
                device_type          = str(row.get("device_mobile", "")),
                region               = str(row.get("region_EU", "")),
                plan                 = str(row.get("plan_premium", "")),
                segment              = row.get("segment"),
            )
            session.add(record)
            rows_written += 1

        # Also save processed parquet for ML training
        out = PROCESSED_DIR / "features.parquet"
        feat_df.to_parquet(out, index=False)
        logger.info(f"[ETL] Saved processed features → {out}")

    logger.info(f"[ETL] Wrote {rows_written:,} rows to DB")
    return rows_written


# ─── Flow ────────────────────────────────────────────────────────────────────

@flow(name="behavior-etl-pipeline", log_prints=True)
def run_etl(raw_path: str | None = None) -> int:
    """End-to-end ETL: extract raw logs → feature engineering → DB load."""
    path = Path(raw_path) if raw_path else RAW_DIR / "user_logs.parquet"
    df        = extract(path)
    feat_df   = transform(df)
    n_written = load(feat_df)
    logger.success(f"[ETL] Pipeline complete. {n_written:,} features stored.")
    return n_written


if __name__ == "__main__":
    run_etl()
