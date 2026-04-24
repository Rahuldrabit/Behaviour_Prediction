"""
simulator.py — Generate realistic synthetic user-behaviour logs.

Each record simulates one "day snapshot" per user, with embedded patterns:
  • Churners  : declining activity over time
  • Fraudsters: anomalous payment spikes on certain days
  • Normal    : stable growth / seasonal noise
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import (
    RAW_DIR, SIM_NUM_USERS, SIM_DAYS,
    SIM_CHURN_RATE, SIM_FRAUD_RATE, RANDOM_SEED,
)

rng = np.random.default_rng(RANDOM_SEED)

DEVICES   = ["mobile", "desktop", "tablet"]
REGIONS   = ["US", "EU", "APAC", "LATAM", "MEA"]
PLANS     = ["free", "basic", "premium"]


# ─── helpers ─────────────────────────────────────────────────────────────────

def _noise(size, scale=1.0):
    return rng.normal(0, scale, size)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ─── per-user profile generation ─────────────────────────────────────────────

def _generate_user_segment(n_users: int, days: int):
    """Return per-user metadata arrays."""
    n_churn  = int(n_users * SIM_CHURN_RATE)
    n_fraud  = int(n_users * SIM_FRAUD_RATE)
    n_normal = n_users - n_churn - n_fraud

    labels = (
        ["churn"]  * n_churn  +
        ["fraud"]  * n_fraud  +
        ["normal"] * n_normal
    )
    rng.shuffle(labels)   # type: ignore[arg-type]

    return np.array(labels)


def _build_daily_records(user_id: int, segment: str, days: int) -> list[dict]:
    """Simulate `days` daily snapshots for one user."""
    base_date = datetime(2024, 1, 1)
    device    = rng.choice(DEVICES, p=[0.55, 0.35, 0.10])
    region    = rng.choice(REGIONS, p=[0.30, 0.25, 0.25, 0.12, 0.08])
    plan      = rng.choice(PLANS,   p=[0.50, 0.30, 0.20])

    records = []
    for d in range(days):
        t = d / days  # normalised time [0,1]
        date = base_date + timedelta(days=d)

        # ── base behaviour ────────────────────────────────────────────────
        if segment == "churn":
            # Activity declines from day ~30 onward
            decay = np.exp(-3 * max(t - 0.3, 0))
            session_dur   = max(0, 15 + 25 * decay + _noise(1, 3)[0])
            pages         = max(0, int(5 + 10 * decay + _noise(1, 2)[0]))
            clicks        = max(0, int(8 + 15 * decay + _noise(1, 3)[0]))
            purchases     = max(0, int(rng.poisson(0.5 * decay)))
            login_freq    = max(0, int(3 + 4 * decay + _noise(1, 1)[0]))
            support_tix   = int(rng.poisson(0.8 * (1 - decay + 0.1)))
            payment_fails = int(rng.poisson(0.3 * (1 - decay + 0.05)))
            amount        = max(0, 20 * decay + _noise(1, 5)[0])

        elif segment == "fraud":
            # Normal base with occasional massive spikes
            spike = 1 if rng.random() < 0.08 else 0
            session_dur   = max(0, 10 + _noise(1, 4)[0] + spike * rng.uniform(60, 180))
            pages         = max(0, int(4 + _noise(1, 2)[0] + spike * rng.integers(20, 50)))
            clicks        = max(0, int(6 + _noise(1, 3)[0] + spike * rng.integers(30, 80)))
            purchases     = max(0, int(rng.poisson(1) + spike * rng.integers(5, 20)))
            login_freq    = max(0, int(2 + _noise(1, 1)[0] + spike * rng.integers(5, 15)))
            support_tix   = int(rng.poisson(0.1))
            payment_fails = int(rng.poisson(0.1 + spike * 2))
            amount        = max(0, 30 + _noise(1, 10)[0] + spike * rng.uniform(200, 2000))

        else:  # normal
            growth = 1 + 0.5 * t
            session_dur   = max(0, 20 * growth + _noise(1, 4)[0])
            pages         = max(0, int(6 * growth + _noise(1, 2)[0]))
            clicks        = max(0, int(10 * growth + _noise(1, 3)[0]))
            purchases     = max(0, int(rng.poisson(0.8 * growth)))
            login_freq    = max(0, int(4 * growth + _noise(1, 1)[0]))
            support_tix   = int(rng.poisson(0.15))
            payment_fails = int(rng.poisson(0.05))
            amount        = max(0, 35 * growth + _noise(1, 8)[0])

        records.append({
            "user_id":         user_id,
            "date":            date.strftime("%Y-%m-%d"),
            "segment":         segment,
            "device_type":     device,
            "region":          region,
            "plan":            plan,
            "session_duration_min": round(session_dur, 2),
            "pages_visited":   pages,
            "clicks":          clicks,
            "purchases":       purchases,
            "purchase_amount": round(amount, 2),
            "login_frequency": login_freq,
            "support_tickets": support_tix,
            "payment_failures":payment_fails,
        })
    return records


# ─── public API ──────────────────────────────────────────────────────────────

def generate_logs(
    n_users: int = SIM_NUM_USERS,
    days:    int = SIM_DAYS,
    save:    bool = True,
) -> pd.DataFrame:
    """Generate full synthetic user-behaviour log dataset."""
    segments = _generate_user_segment(n_users, days)

    all_records: list[dict] = []
    for uid, seg in enumerate(segments):
        all_records.extend(_build_daily_records(uid, seg, days))

    df = pd.DataFrame(all_records)

    if save:
        out = RAW_DIR / "user_logs.parquet"
        df.to_parquet(out, index=False)
        print(f"[simulator] Saved {len(df):,} rows → {out}")

    return df


if __name__ == "__main__":
    df = generate_logs()
    print(df.head())
    print(df["segment"].value_counts())
