"""
feature_engineering.py — Compute model-ready feature vectors from raw logs.

Produces one row per user with:
  • RFM (Recency, Frequency, Monetary)
  • Session statistics + trend
  • Engagement composite score
  • Rolling 7/30-day averages
  • Risk signals (z-score anomaly, support tickets, payment failures)
"""
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import ROLLING_WINDOWS


# ─── feature column registry (used by model training) ────────────────────────
FEATURE_COLUMNS = [
    "recency_days",
    "frequency_30d",
    "monetary_30d",
    "avg_session_dur",
    "session_trend",
    "avg_pages",
    "avg_clicks",
    "engagement_score",
    "support_tickets_30d",
    "payment_failures_30d",
    "anomaly_score",
    "logins_7d",
    "logins_30d",
    "purchases_7d",
    "purchases_30d",
    "device_mobile",
    "device_tablet",
    "region_EU",
    "region_APAC",
    "region_LATAM",
    "region_MEA",
    "plan_basic",
    "plan_premium",
]


def _recency(df: pd.DataFrame) -> pd.Series:
    """Days since last login, relative to dataset max date."""
    last_active = df.groupby("user_id")["date"].max()
    max_date    = df["date"].max()
    return (pd.to_datetime(max_date) - pd.to_datetime(last_active)).dt.days


def _frequency(df: pd.DataFrame, window: int = 30) -> pd.Series:
    """Number of login days in last `window` days."""
    cutoff = pd.to_datetime(df["date"].max()) - pd.Timedelta(days=window)
    recent = df[pd.to_datetime(df["date"]) >= cutoff]
    return recent.groupby("user_id")["login_frequency"].sum()


def _monetary(df: pd.DataFrame, window: int = 30) -> pd.Series:
    """Total purchase amount in last `window` days."""
    cutoff = pd.to_datetime(df["date"].max()) - pd.Timedelta(days=window)
    recent = df[pd.to_datetime(df["date"]) >= cutoff]
    return recent.groupby("user_id")["purchase_amount"].sum()


def _session_trend(df: pd.DataFrame) -> pd.Series:
    """OLS slope of session_duration over time per user (positive = growing)."""
    def _slope(g):
        if len(g) < 3:
            return 0.0
        x = np.arange(len(g))
        slope, *_ = stats.linregress(x, g["session_duration_min"])
        return float(slope)

    df2 = df.sort_values(["user_id", "date"])
    return df2.groupby("user_id").apply(_slope)


def _rolling_mean(df: pd.DataFrame, col: str, window: int) -> pd.Series:
    cutoff = pd.to_datetime(df["date"].max()) - pd.Timedelta(days=window)
    recent = df[pd.to_datetime(df["date"]) >= cutoff]
    return recent.groupby("user_id")[col].mean()


def _anomaly_score(df: pd.DataFrame) -> pd.Series:
    """Mean z-score of purchase_amount per user (high = anomalous spikes)."""
    global_mean = df["purchase_amount"].mean()
    global_std  = df["purchase_amount"].std() + 1e-9

    def _user_z(g):
        return float(np.abs((g["purchase_amount"] - global_mean) / global_std).mean())

    return df.groupby("user_id").apply(_user_z)


def _engagement_score(avg_pages, avg_clicks, avg_session, freq_30d) -> pd.Series:
    """Composite score normalised to [0, 1]."""
    raw = (
        0.30 * avg_pages / (avg_pages.max() + 1e-9) +
        0.25 * avg_clicks / (avg_clicks.max() + 1e-9) +
        0.25 * avg_session / (avg_session.max() + 1e-9) +
        0.20 * freq_30d / (freq_30d.max() + 1e-9)
    )
    return raw.clip(0, 1)


# ─── main entry-point ────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given raw daily logs DataFrame, return one-row-per-user feature DataFrame.

    Parameters
    ----------
    df : raw logs (output of simulator or ingestion)

    Returns
    -------
    features_df : wide user feature table, ready for model training/inference
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    users = df.groupby("user_id")

    feat = pd.DataFrame(index=df["user_id"].unique())
    feat.index.name = "user_id"

    # ── RFM ──────────────────────────────────────────────────────────────────
    feat["recency_days"]  = _recency(df)
    feat["frequency_30d"] = _frequency(df, 30).reindex(feat.index, fill_value=0)
    feat["monetary_30d"]  = _monetary(df, 30).reindex(feat.index,   fill_value=0)

    # ── Session stats ─────────────────────────────────────────────────────────
    feat["avg_session_dur"] = users["session_duration_min"].mean()
    feat["session_trend"]   = _session_trend(df).reindex(feat.index, fill_value=0)

    # ── Page / click averages ────────────────────────────────────────────────
    feat["avg_pages"]  = users["pages_visited"].mean()
    feat["avg_clicks"] = users["clicks"].mean()

    # ── Rolling windows ───────────────────────────────────────────────────────
    feat["logins_7d"]    = _rolling_mean(df, "login_frequency", 7).reindex(feat.index, fill_value=0)
    feat["logins_30d"]   = _rolling_mean(df, "login_frequency", 30).reindex(feat.index, fill_value=0)
    feat["purchases_7d"] = _rolling_mean(df, "purchases", 7).reindex(feat.index, fill_value=0)
    feat["purchases_30d"]= _rolling_mean(df, "purchases", 30).reindex(feat.index, fill_value=0)

    # ── Risk signals ──────────────────────────────────────────────────────────
    feat["support_tickets_30d"]  = _rolling_mean(df, "support_tickets", 30).reindex(feat.index, fill_value=0)
    feat["payment_failures_30d"] = _rolling_mean(df, "payment_failures", 30).reindex(feat.index, fill_value=0)
    feat["anomaly_score"]        = _anomaly_score(df).reindex(feat.index, fill_value=0)

    # ── Engagement composite ──────────────────────────────────────────────────
    feat["engagement_score"] = _engagement_score(
        feat["avg_pages"], feat["avg_clicks"],
        feat["avg_session_dur"], feat["frequency_30d"],
    )

    # ── Categorical encoding ──────────────────────────────────────────────────
    meta = df.groupby("user_id")[["device_type", "region", "plan", "segment"]].last()
    feat = feat.join(meta)

    feat["device_mobile"] = (feat["device_type"] == "mobile").astype(int)
    feat["device_tablet"] = (feat["device_type"] == "tablet").astype(int)
    feat["region_EU"]     = (feat["region"] == "EU").astype(int)
    feat["region_APAC"]   = (feat["region"] == "APAC").astype(int)
    feat["region_LATAM"]  = (feat["region"] == "LATAM").astype(int)
    feat["region_MEA"]    = (feat["region"] == "MEA").astype(int)
    feat["plan_basic"]    = (feat["plan"] == "basic").astype(int)
    feat["plan_premium"]  = (feat["plan"] == "premium").astype(int)

    # ── Target labels ─────────────────────────────────────────────────────────
    feat["is_churn"]  = (feat["segment"] == "churn").astype(int)
    feat["is_fraud"]  = (feat["segment"] == "fraud").astype(int)

    feat = feat.drop(columns=["device_type", "region", "plan"])
    feat = feat.fillna(0)

    return feat.reset_index()
