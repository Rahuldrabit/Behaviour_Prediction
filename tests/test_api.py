"""
tests/test_api.py — Integration tests for the FastAPI endpoints.
Uses httpx.AsyncClient with in-process ASGI transport (no server needed).
"""
import sys
from pathlib import Path
import pytest
import pytest_asyncio

sys.path.append(str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
async def client():
    from httpx import AsyncClient, ASGITransport
    from src.api.main import app
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test"
    ) as ac:
        yield ac


@pytest.mark.anyio
async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status"    in data
    assert "timestamp" in data
    assert "db_ok"     in data


@pytest.mark.anyio
async def test_ingest_event(client):
    payload = {
        "user_id": 9999,
        "date": "2024-06-01",
        "session_duration_min": 25.0,
        "pages_visited": 7,
        "clicks": 12,
        "purchases": 1,
        "purchase_amount": 39.99,
        "login_frequency": 3,
        "support_tickets": 0,
        "payment_failures": 0,
        "device_type": "mobile",
        "region": "US",
        "plan": "free",
        "segment": "normal",
    }
    resp = await client.post("/ingest/event", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["rows_received"] == 1
    assert data["status"] == "ok"


@pytest.mark.anyio
async def test_ingest_batch(client):
    events = [
        {"user_id": i, "date": "2024-06-01", "session_duration_min": 10.0,
         "pages_visited": 3, "clicks": 5, "purchases": 0, "purchase_amount": 0.0,
         "login_frequency": 1, "support_tickets": 0, "payment_failures": 0,
         "device_type": "desktop", "region": "EU", "plan": "basic", "segment": "normal"}
        for i in range(5)
    ]
    resp = await client.post("/ingest/batch", json={"events": events})
    assert resp.status_code == 200
    assert resp.json()["rows_received"] == 5


@pytest.mark.anyio
async def test_prediction_stats(client):
    resp = await client.get("/predictions/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert "churn" in data
    assert "fraud" in data


@pytest.mark.anyio
async def test_recent_predictions(client):
    resp = await client.get("/predictions/recent?limit=10")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.anyio
async def test_alerts_endpoint(client):
    resp = await client.get("/alerts")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.anyio
async def test_models_endpoint(client):
    resp = await client.get("/models")
    assert resp.status_code == 200
    data = resp.json()
    assert "churn"      in data
    assert "fraud"      in data
    assert "engagement" in data


@pytest.mark.anyio
async def test_predict_no_model_graceful(client):
    """Should return 503 (no trained model) not 500."""
    payload = {
        "user_id": 42,
        "model_type": "churn",
        "features": {"recency_days": 5.0, "frequency_30d": 10.0},
    }
    resp = await client.post("/predict", json=payload)
    assert resp.status_code in (200, 503)
