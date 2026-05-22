"""
FastAPI Router — Core Analysis Endpoints (async, rate-limited, authenticated).
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Depends, Query, Request, BackgroundTasks
from sqlalchemy.orm import Session
from slowapi.errors import RateLimitExceeded

from app.core.config import settings
from app.core.rate_limit import limiter
from app.core.security import verify_api_key, sanitize_input
from app.models.schemas import (
    IdeaRequest, AnalysisResponse,
    SimilarStartupsRequest, SimilarStartupsResponse,
    SentimentRequest, SentimentResponse,
    HealthResponse,
)
from app.services.analyzer import analyze_idea, get_similar_startups, get_sentiment_score
from app.services.database import get_db, save_analysis, get_analysis_history, get_dashboard_stats
from app.ml.predictor import model_store, get_eval_metrics
from app.routers.metrics import increment_metric

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check — verify API and model status",
)
async def health_check():
    from app.core.cache import cache
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        models_loaded=model_store.is_ready,
        message="AI Startup Idea Validator API is running.",
    )


@router.post(
    "/analyze-idea",
    response_model=AnalysisResponse,
    tags=["Analysis"],
    summary="Full startup idea analysis: NLP + Web Intelligence + ML",
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit(settings.RATE_LIMIT_ANALYZE)
async def analyze_idea_endpoint(
    request: Request,
    body: IdeaRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    increment_metric("analyze")
    try:
        result = await analyze_idea(body)

        def _persist():
            from app.services.database import _SessionLocal
            session = _SessionLocal()
            try:
                save_analysis(
                    db=session,
                    analysis_data={
                        "idea": result.idea,
                        "category": result.category,
                        "target_market": result.target_market,
                        "viability_score": result.viability_score,
                        "viability_label": result.viability_label,
                        "sentiment_label": result.sentiment.label,
                        "sentiment_polarity": result.sentiment.polarity,
                        "market_saturation": result.market_saturation,
                        "trend_score": result.trend_score,
                        "top_keywords": [kw.keyword for kw in result.top_keywords],
                        "predictions": [p.model_dump() for p in result.predictions],
                        "insights": [i.model_dump() for i in result.insights],
                        "suggestions": result.suggestions,
                        "processing_time": result.processing_time_seconds,
                    },
                    signals=result.market_signals,
                )
            except Exception as db_exc:
                logger.warning("DB persistence failed (non-fatal): %s", db_exc)
            finally:
                session.close()

        background_tasks.add_task(_persist)
        return result

    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except RateLimitExceeded:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /analyze-idea")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")


@router.post(
    "/get-similar-startups",
    response_model=SimilarStartupsResponse,
    tags=["Market Intelligence"],
    summary="Find similar startups using semantic similarity",
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit(settings.RATE_LIMIT_GENERAL)
async def similar_startups_endpoint(
    request: Request,
    body: SimilarStartupsRequest,
):
    try:
        return await get_similar_startups(body.idea, limit=body.limit)
    except Exception as exc:
        logger.exception("Error in /get-similar-startups")
        raise HTTPException(status_code=500, detail=str(exc))


@router.post(
    "/sentiment-score",
    response_model=SentimentResponse,
    tags=["NLP"],
    summary="Standalone sentiment analysis with keyword extraction",
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit(settings.RATE_LIMIT_GENERAL)
async def sentiment_endpoint(request: Request, body: SentimentRequest):
    try:
        return await get_sentiment_score(body.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get(
    "/history",
    tags=["Data"],
    summary="Retrieve past analysis results (paginated)",
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit(settings.RATE_LIMIT_GENERAL)
async def history_endpoint(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    records = get_analysis_history(db, limit=limit, offset=offset)
    return {
        "total": len(records),
        "offset": offset,
        "limit": limit,
        "results": [
            {
                "id": r.id,
                "idea": r.idea,
                "category": r.category,
                "viability_score": r.viability_score,
                "viability_label": r.viability_label,
                "sentiment_label": r.sentiment_label,
                "market_saturation": r.market_saturation,
                "trend_score": r.trend_score,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in records
        ],
    }


@router.get(
    "/dashboard-stats",
    tags=["Data"],
    summary="Aggregate statistics for Power BI dashboard",
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit(settings.RATE_LIMIT_GENERAL)
async def dashboard_stats_endpoint(request: Request, db: Session = Depends(get_db)):
    return get_dashboard_stats(db)


@router.get(
    "/eval-metrics",
    tags=["ML"],
    summary="Model evaluation metrics (accuracy, precision, recall, F1, CV)",
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit(settings.RATE_LIMIT_GENERAL)
async def eval_metrics_endpoint(request: Request):
    if not model_store.is_ready:
        model_store.initialize()
    return get_eval_metrics()
