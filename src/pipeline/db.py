"""
db.py — SQLAlchemy models and DB connection factory.
Supports SQLite (default) and PostgreSQL (via DATABASE_URL env var).
"""
from datetime import datetime
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import DATABASE_URL

from sqlalchemy import (
    create_engine, Column, Integer, Float, String,
    DateTime, Boolean, Text, JSON, ForeignKey, Index,
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from contextlib import contextmanager

Base = declarative_base()

# ─── Models ──────────────────────────────────────────────────────────────────

class UserFeature(Base):
    """Per-user aggregated feature vector (updated by ETL pipeline)."""
    __tablename__ = "user_features"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    user_id          = Column(Integer, nullable=False, index=True)
    computed_at      = Column(DateTime, default=datetime.utcnow)

    # RFM features
    recency_days     = Column(Float)
    frequency_30d    = Column(Float)
    monetary_30d     = Column(Float)

    # Session stats
    avg_session_dur  = Column(Float)
    session_trend    = Column(Float)   # slope (positive = growing)

    # Engagement
    avg_pages        = Column(Float)
    avg_clicks       = Column(Float)
    engagement_score = Column(Float)

    # Risk signals
    support_tickets_30d  = Column(Float)
    payment_failures_30d = Column(Float)
    anomaly_score        = Column(Float)

    # Rolling averages
    logins_7d        = Column(Float)
    logins_30d       = Column(Float)
    purchases_7d     = Column(Float)
    purchases_30d    = Column(Float)

    # Meta
    device_type      = Column(String(20))
    region           = Column(String(10))
    plan             = Column(String(20))
    segment          = Column(String(20))   # ground-truth label

    __table_args__ = (
        Index("ix_user_features_user_computed", "user_id", "computed_at"),
    )


class Prediction(Base):
    """Predictions made by the serving API."""
    __tablename__ = "predictions"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    user_id         = Column(Integer, nullable=False, index=True)
    predicted_at    = Column(DateTime, default=datetime.utcnow)
    model_type      = Column(String(20))   # churn / fraud / engagement
    model_version   = Column(String(50))
    prediction      = Column(Float)        # probability or score
    label           = Column(String(20))   # human readable
    confidence      = Column(Float)
    input_features  = Column(JSON)

    __table_args__ = (
        Index("ix_predictions_user_model", "user_id", "model_type"),
    )


class Alert(Base):
    """Data-drift and performance alerts."""
    __tablename__ = "alerts"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    created_at  = Column(DateTime, default=datetime.utcnow)
    alert_type  = Column(String(50))   # drift / performance / retrain
    severity    = Column(String(20))   # info / warning / critical
    model_type  = Column(String(20))
    feature     = Column(String(100))
    metric_name = Column(String(100))
    metric_val  = Column(Float)
    threshold   = Column(Float)
    message     = Column(Text)
    resolved    = Column(Boolean, default=False)


class ModelMetric(Base):
    """Snapshot of model evaluation metrics after each training run."""
    __tablename__ = "model_metrics"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    logged_at    = Column(DateTime, default=datetime.utcnow)
    model_type   = Column(String(20))
    model_version= Column(String(50))
    run_id       = Column(String(100))
    accuracy     = Column(Float)
    precision    = Column(Float)
    recall       = Column(Float)
    f1_score     = Column(Float)
    roc_auc      = Column(Float)
    rmse         = Column(Float)   # for regression (engagement)
    extra        = Column(JSON)


# ─── Engine & Session Factory ────────────────────────────────────────────────

def get_engine(url: str = DATABASE_URL):
    kwargs = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, echo=False, **kwargs)


def init_db(url: str = DATABASE_URL):
    """Create all tables (idempotent)."""
    engine = get_engine(url)
    Base.metadata.create_all(engine)
    return engine


_engine = None
_SessionLocal = None


def get_session_factory(url: str = DATABASE_URL):
    global _engine, _SessionLocal
    if _SessionLocal is None:
        _engine = init_db(url)
        _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)
    return _SessionLocal


@contextmanager
def db_session() -> Session:
    """Context-manager that yields a DB session and handles commit/rollback."""
    factory = get_session_factory()
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
