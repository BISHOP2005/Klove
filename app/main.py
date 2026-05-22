"""
FastAPI Application Entry Point — production configuration.
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.core.config import settings
from app.core.logging_config import setup_logging
from app.core.rate_limit import limiter
from app.core.security import PUBLIC_PATHS
from app.routers.analysis import router as analysis_router
from app.routers.metrics import router as metrics_router
from app.routers.feedback import router as feedback_router
from app.ml.predictor import model_store
from app.services.scraper_async import _scraper
from pathlib import Path

setup_logging(level=settings.LOG_LEVEL, fmt=settings.LOG_FORMAT)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("  AI Startup Idea Validator v%s [%s]", settings.VERSION, settings.ENVIRONMENT)
    logger.info("=" * 60)

    logger.info("Loading ML models...")
    model_store.initialize()
    logger.info("ML models ready. is_ready=%s", model_store.is_ready)

    yield

    await _scraper.close()
    logger.info("Shutdown complete.")


app = FastAPI(
    title=settings.APP_NAME,
    description="""
## AI Startup Idea Validator — Production Market Intelligence Engine

- **Semantic NLP**: Sentence-BERT, RAKE, LDA topic modeling
- **Async Web Intelligence**: httpx concurrent scraping with Redis cache
- **ML Ensemble**: sklearn Pipelines + GridSearchCV + feedback retraining
- **Security**: API key auth, rate limiting, input sanitization
- **Observability**: Structured JSON logs, `/metrics/live` endpoint

### Core Endpoints
| Endpoint | Description |
|---|---|
| `POST /analyze-idea` | Full analysis pipeline |
| `POST /get-similar-startups` | Semantic similarity search |
| `POST /sentiment-score` | Standalone NLP |
| `POST /feedback` | Prediction feedback for retraining |
| `GET /metrics/live` | Real-time operational metrics |
| `GET /history` | Past analyses |
| `GET /dashboard-stats` | Power BI aggregates |
| `GET /eval-metrics` | ML evaluation metrics |
| `GET /health` | Health check |
    """,
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed = round((time.time() - start) * 1000, 1)
    logger.info(
        "%s %s → %d [%.1fms]",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
        extra={"path": request.url.path, "status": response.status_code, "duration_ms": elapsed},
    )
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, RateLimitExceeded):
        raise exc
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error.", "type": type(exc).__name__},
    )


app.include_router(analysis_router)
app.include_router(metrics_router)
app.include_router(feedback_router)

try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app, endpoint="/metrics/prometheus")
    logger.info("Prometheus metrics at /metrics/prometheus")
except ImportError:
    logger.info("prometheus-fastapi-instrumentator not installed — skipping")


_frontend = Path(__file__).parent.parent / "frontend"
if _frontend.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/dashboard", StaticFiles(directory=str(_frontend), html=True), name="dashboard")


@app.get("/", tags=["System"])
async def root():
    return {
        "message": "AI Startup Idea Validator API",
        "version": settings.VERSION,
        "docs": "/docs",
        "health": "/health",
        "dashboard": "/dashboard",
        "metrics": "/metrics/live",
        "status": "running",
    }
