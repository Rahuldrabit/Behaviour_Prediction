"""
tests/test_simulator.py — Unit tests for data simulation.
"""
import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))


def test_generate_logs_shape():
    from src.data_ingestion.simulator import generate_logs
    df = generate_logs(n_users=100, days=10, save=False)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1000              # 100 users × 10 days
    assert "user_id" in df.columns
    assert "segment" in df.columns


def test_segment_distribution():
    from src.data_ingestion.simulator import generate_logs
    from config import SIM_CHURN_RATE, SIM_FRAUD_RATE
    df = generate_logs(n_users=1000, days=1, save=False)
    counts = df["segment"].value_counts(normalize=True)
    assert abs(counts.get("churn", 0) - SIM_CHURN_RATE)  < 0.05
    assert abs(counts.get("fraud", 0) - SIM_FRAUD_RATE)  < 0.02


def test_no_negative_values():
    from src.data_ingestion.simulator import generate_logs
    df = generate_logs(n_users=50, days=5, save=False)
    numeric = ["session_duration_min", "pages_visited", "clicks",
               "purchases", "purchase_amount", "login_frequency",
               "support_tickets", "payment_failures"]
    for col in numeric:
        assert (df[col] >= 0).all(), f"{col} has negative values"


def test_required_columns():
    from src.data_ingestion.simulator import generate_logs
    df = generate_logs(n_users=10, days=5, save=False)
    required = ["user_id", "date", "segment", "device_type",
                "region", "plan", "session_duration_min",
                "purchase_amount", "login_frequency"]
    for col in required:
        assert col in df.columns, f"Missing column: {col}"
