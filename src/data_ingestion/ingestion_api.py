"""
ingestion_api.py — FastAPI router for batch and single-event data ingestion.
"""
import uuid
import pandas as pd
from datetime import datetime
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File
from loguru import logger
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import RAW_DIR
from src.api.schemas import UserEvent, BatchIngestRequest, IngestResponse

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


def _append_to_parquet(df: pd.DataFrame):
    """Append new rows to raw data parquet (or create it if new)."""
    path = RAW_DIR / "user_logs.parquet"
    if path.exists():
        existing = pd.read_parquet(path)
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df
    combined.to_parquet(path, index=False)


@router.post("/event", response_model=IngestResponse, summary="Ingest a single user event")
async def ingest_event(event: UserEvent):
    """Accept a single user behaviour event and append to raw store."""
    try:
        df = pd.DataFrame([event.model_dump()])
        _append_to_parquet(df)
        return IngestResponse(
            status="ok",
            rows_received=1,
            message=f"Event for user {event.user_id} ingested",
        )
    except Exception as e:
        logger.error(f"[ingest] Single event error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch", response_model=IngestResponse, summary="Ingest a batch of events")
async def ingest_batch(request: BatchIngestRequest):
    """Accept a batch of user events and append to raw store."""
    try:
        rows = [e.model_dump() for e in request.events]
        df   = pd.DataFrame(rows)
        _append_to_parquet(df)
        return IngestResponse(
            status="ok",
            rows_received=len(rows),
            message=f"Batch of {len(rows)} events ingested",
        )
    except Exception as e:
        logger.error(f"[ingest] Batch error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/csv", response_model=IngestResponse, summary="Upload CSV file")
async def ingest_csv(file: UploadFile = File(...)):
    """Upload a CSV file of user events."""
    try:
        import io
        content = await file.read()
        df      = pd.read_csv(io.BytesIO(content))
        _append_to_parquet(df)
        return IngestResponse(
            status="ok",
            rows_received=len(df),
            message=f"CSV '{file.filename}' ingested ({len(df)} rows)",
        )
    except Exception as e:
        logger.error(f"[ingest] CSV error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
