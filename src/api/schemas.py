"""
schemas.py — Pydantic request/response models for the FastAPI service.
"""
from __future__ import annotations
from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field


# ─── Ingestion ────────────────────────────────────────────────────────────────

class UserEvent(BaseModel):
    user_id:              int
    date:                 str = Field(..., example="2024-03-15")
    session_duration_min: float = Field(ge=0, default=0.0)
    pages_visited:        int   = Field(ge=0, default=0)
    clicks:               int   = Field(ge=0, default=0)
    purchases:            int   = Field(ge=0, default=0)
    purchase_amount:      float = Field(ge=0, default=0.0)
    login_frequency:      int   = Field(ge=0, default=0)
    support_tickets:      int   = Field(ge=0, default=0)
    payment_failures:     int   = Field(ge=0, default=0)
    device_type:          str   = Field(default="mobile")
    region:               str   = Field(default="US")
    plan:                 str   = Field(default="free")
    segment:              str   = Field(default="normal")


class BatchIngestRequest(BaseModel):
    events: list[UserEvent]


class IngestResponse(BaseModel):
    status:        str
    rows_received: int
    message:       str


# ─── Prediction ───────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    user_id:    int
    model_type: str = Field(default="churn", pattern="^(churn|fraud|engagement)$")
    features:   dict[str, float] = Field(default_factory=dict,
        description="Feature dict; keys must match FEATURE_COLUMNS")


class BatchPredictRequest(BaseModel):
    model_type: str = Field(default="churn", pattern="^(churn|fraud|engagement)$")
    users:      list[dict[str, Any]]


class PredictResponse(BaseModel):
    user_id:       int
    model_type:    str
    model_version: str
    prediction:    float
    label:         str
    confidence:    float
    predicted_at:  str
    top_features:  Optional[dict[str, float]] = None


# ─── Dashboard / Status ───────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status:       str
    timestamp:    str
    models_ready: dict[str, bool]
    db_ok:        bool


class AlertOut(BaseModel):
    id:          int
    created_at:  datetime
    alert_type:  str
    severity:    str
    model_type:  str
    feature:     Optional[str]
    metric_name: Optional[str]
    metric_val:  Optional[float]
    threshold:   Optional[float]
    message:     str
    resolved:    bool

    class Config:
        from_attributes = True


class MetricsResponse(BaseModel):
    model_type: str
    accuracy:   Optional[float] = None
    precision:  Optional[float] = None
    recall:     Optional[float] = None
    f1:         Optional[float] = None
    roc_auc:    Optional[float] = None
    rmse:       Optional[float] = None
    n_samples:  Optional[int]   = None


class ModelVersionInfo(BaseModel):
    model_type: str
    version:    str
    stage:      str
    run_id:     str


class RecentPrediction(BaseModel):
    id:            int
    user_id:       int
    predicted_at:  datetime
    model_type:    str
    model_version: str
    prediction:    float
    label:         str
    confidence:    float

    class Config:
        from_attributes = True


class DriftReport(BaseModel):
    feature:     str
    psi:         float
    ks_stat:     float
    ks_pval:     float
    psi_drift:   bool
    ks_drift:    bool
    severity:    str
    model_type:  str
    detected_at: str
