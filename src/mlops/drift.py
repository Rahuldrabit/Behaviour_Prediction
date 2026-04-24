"""
drift.py — Data drift detection using PSI and KS-test.

- Population Stability Index (PSI): compares feature distributions
- Kolmogorov-Smirnov test: statistical test for numerical drift
- Fires Alert records into the DB when thresholds are exceeded
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime
from pathlib import Path
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import PSI_THRESHOLD, KS_PVALUE_THRESH, PROCESSED_DIR
from src.pipeline.db import db_session, Alert
from src.pipeline.feature_engineering import FEATURE_COLUMNS


# ─── PSI ─────────────────────────────────────────────────────────────────────

def _psi_score(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between two distributions."""
    # Build bins from expected
    breakpoints = np.linspace(expected.min(), expected.max(), bins + 1)
    breakpoints[0]  = -np.inf
    breakpoints[-1] = np.inf

    exp_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    act_pct = np.histogram(actual,   bins=breakpoints)[0] / len(actual)

    # Avoid division by zero / log(0)
    exp_pct = np.where(exp_pct == 0, 1e-6, exp_pct)
    act_pct = np.where(act_pct == 0, 1e-6, act_pct)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


# ─── KS-test ─────────────────────────────────────────────────────────────────

def _ks_drift(expected: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Return (statistic, p_value) from two-sample KS test."""
    stat, pval = stats.ks_2samp(expected, actual)
    return float(stat), float(pval)


# ─── Main drift report ───────────────────────────────────────────────────────

def detect_drift(
    reference_df: pd.DataFrame,
    current_df:   pd.DataFrame,
    model_type:   str = "all",
    save_alerts:  bool = True,
) -> list[dict]:
    """
    Compare reference vs current feature distributions.

    Parameters
    ----------
    reference_df : baseline feature DataFrame (training distribution)
    current_df   : new/recent feature DataFrame
    model_type   : tag for alert records
    save_alerts  : whether to persist alerts to DB

    Returns
    -------
    List of drift report dicts
    """
    reports = []
    numeric_cols = [c for c in FEATURE_COLUMNS if c in reference_df.columns
                    and c in current_df.columns
                    and reference_df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]

    for col in numeric_cols:
        ref_vals = reference_df[col].dropna().values
        cur_vals = current_df[col].dropna().values

        if len(ref_vals) < 30 or len(cur_vals) < 30:
            continue

        psi      = _psi_score(ref_vals, cur_vals)
        ks_stat, ks_pval = _ks_drift(ref_vals, cur_vals)

        has_psi_drift = psi > PSI_THRESHOLD
        has_ks_drift  = ks_pval < KS_PVALUE_THRESH

        severity = "info"
        if has_psi_drift and has_ks_drift:
            severity = "critical"
        elif has_psi_drift or has_ks_drift:
            severity = "warning"

        report = {
            "feature":      col,
            "psi":          round(psi, 4),
            "ks_stat":      round(ks_stat, 4),
            "ks_pval":      round(ks_pval, 4),
            "psi_drift":    has_psi_drift,
            "ks_drift":     has_ks_drift,
            "severity":     severity,
            "model_type":   model_type,
            "detected_at":  datetime.utcnow().isoformat(),
        }
        reports.append(report)

        if severity != "info" and save_alerts:
            _save_alert(report)

    logger.info(f"[drift] Checked {len(numeric_cols)} features. "
                f"Drifted: {sum(r['psi_drift'] or r['ks_drift'] for r in reports)}")
    return reports


def _save_alert(report: dict):
    with db_session() as session:
        session.add(Alert(
            alert_type  = "drift",
            severity    = report["severity"],
            model_type  = report["model_type"],
            feature     = report["feature"],
            metric_name = "PSI",
            metric_val  = report["psi"],
            threshold   = PSI_THRESHOLD,
            message     = (
                f"Drift detected in '{report['feature']}': "
                f"PSI={report['psi']:.4f}, KS p={report['ks_pval']:.4f}"
            ),
        ))


# ─── Helper: load reference from processed parquet ───────────────────────────

def load_reference() -> pd.DataFrame | None:
    path = PROCESSED_DIR / "features.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return None


if __name__ == "__main__":
    import json
    ref = load_reference()
    if ref is not None:
        # Simulate current by adding noise
        cur = ref.copy()
        numeric = ref.select_dtypes(include="number").columns
        cur[numeric] = cur[numeric] + np.random.normal(0, cur[numeric].std() * 0.3)
        reports = detect_drift(ref, cur, model_type="test")
        print(json.dumps(reports[:5], indent=2))
