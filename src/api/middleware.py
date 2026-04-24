"""
middleware.py — CORS, request logging, and global error handling.
"""
import time
import uuid
from fastapi import Request, Response
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        req_id   = str(uuid.uuid4())[:8]
        start    = time.perf_counter()
        logger.info(f"[{req_id}] → {request.method} {request.url.path}")

        try:
            response: Response = await call_next(request)
        except Exception as exc:
            logger.error(f"[{req_id}] Unhandled error: {exc}")
            raise

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            f"[{req_id}] ← {response.status_code} "
            f"({elapsed:.1f} ms)"
        )
        response.headers["X-Request-ID"]      = req_id
        response.headers["X-Response-Time"]   = f"{elapsed:.1f}ms"
        return response


def add_middleware(app):
    """Register all middleware on the given FastAPI app."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],          # restrict in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestLoggingMiddleware)
