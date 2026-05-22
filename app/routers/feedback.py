"""
Feedback loop — store user ratings and trigger periodic retraining.
"""

import logging
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Request
from sqlalchemy.orm import Session

from app.core.rate_limit import limiter
from app.core.config import settings
from app.core.security import verify_api_key, sanitize_input
from app.models.schemas import FeedbackRequest
from app.ml.predictor import model_store
from app.services.database import get_db, save_feedback

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/feedback", tags=["Feedback"])


def _maybe_retrain():
    if model_store.is_ready:
        model_store.record_feedback()


@router.post(
    "",
    summary="Submit prediction feedback for model improvement",
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit(settings.RATE_LIMIT_GENERAL)
async def submit_feedback(
    request: Request,
    body: FeedbackRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    idea = sanitize_input(body.idea)
    try:
        record = save_feedback(
            db,
            analysis_id=body.analysis_id,
            idea=idea,
            helpful=body.helpful,
            predicted_viable=body.predicted_viable,
            actual_viable=body.actual_viable,
            features={},
        )
        background_tasks.add_task(_maybe_retrain)
        return {
            "status": "accepted",
            "feedback_id": record.id,
            "retrain_pending": (
                model_store.is_ready
                and model_store.feedback_count >= settings.MODEL_RETRAIN_THRESHOLD - 1
            ),
        }
    except Exception as exc:
        logger.exception("Feedback save failed")
        raise HTTPException(status_code=500, detail=str(exc))
