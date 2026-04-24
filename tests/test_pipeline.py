"""
tests/test_pipeline.py — Unit tests for feature engineering and ETL.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def raw_df():
    """Small synthetic raw log for testing."""
    from src.data_ingestion.simulator import generate_logs
    return generate_logs(n_users=50, days=30, save=False)


def test_build_features_shape(raw_df):
    from src.pipeline.feature_engineering import build_features
    feat = build_features(raw_df)
    assert isinstance(feat, pd.DataFrame)
    assert len(feat) == 50              # one row per user
    assert "user_id" in feat.columns


def test_feature_columns_present(raw_df):
    from src.pipeline.feature_engineering import build_features, FEATURE_COLUMNS
    feat = build_features(raw_df)
    for col in FEATURE_COLUMNS:
        assert col in feat.columns, f"Missing feature: {col}"


def test_no_nulls_in_features(raw_df):
    from src.pipeline.feature_engineering import build_features
    feat = build_features(raw_df)
    assert feat.isnull().sum().sum() == 0, "Feature matrix contains NaN values"


def test_labels_present(raw_df):
    from src.pipeline.feature_engineering import build_features
    feat = build_features(raw_df)
    assert "is_churn"  in feat.columns
    assert "is_fraud"  in feat.columns
    assert set(feat["is_churn"].unique()).issubset({0, 1})
    assert set(feat["is_fraud"].unique()).issubset({0, 1})


def test_engagement_score_range(raw_df):
    from src.pipeline.feature_engineering import build_features
    feat = build_features(raw_df)
    assert (feat["engagement_score"] >= 0).all()
    assert (feat["engagement_score"] <= 1).all()


def test_db_init():
    from src.pipeline.db import init_db, db_session
    import sqlalchemy as sa
    engine = init_db("sqlite:///:memory:")
    with engine.connect() as conn:
        result = conn.execute(sa.text("SELECT name FROM sqlite_master WHERE type='table'"))
        tables = {row[0] for row in result}
    assert "user_features" in tables
    assert "predictions"   in tables
    assert "alerts"        in tables
