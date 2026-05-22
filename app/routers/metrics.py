"""
Real-time metrics and observability endpoints.
"""

import logging
import time
from typing import Dict

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.cache import cache
from app.core.config import settings
from app.ml.predictor import model_store
from app.services.database import get_db, get_dashboard_stats

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/metrics", tags=["Metrics"])

_start_time = time.time()
_request_counts: Dict[str, int] = {"analyze": 0, "total": 0}


def increment_metric(endpoint: str) -> None:
    _request_counts["total"] += 1
    if endpoint in _request_counts:
        _request_counts[endpoint] += 1


@router.get("/live", summary="Live operational metrics")
async def live_metrics(db: Session = Depends(get_db)):
    """Polling-friendly metrics for dashboards."""
    stats = get_dashboard_stats(db)
    return {
        "uptime_seconds": round(time.time() - _start_time, 1),
        "version": settings.VERSION,
        "environment": settings.ENVIRONMENT,
        "models_loaded": model_store.is_ready,
        "cache": cache.stats(),
        "request_counts": _request_counts,
        "dashboard": stats,
    }


@router.get("/cache", summary="Cache layer statistics")
async def cache_stats():
    return cache.stats()
