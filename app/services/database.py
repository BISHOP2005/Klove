"""
Data persistence layer using SQLite via SQLAlchemy.
Stores every analysis request and result for dashboard consumption.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from sqlalchemy import (
    create_engine, Column, Integer, String, Float,
    DateTime, Text, Boolean, Index
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session

logger = logging.getLogger(__name__)

# ─── Database Setup ───────────────────────────────────────────────────────────

_DB_PATH = Path(__file__).parent.parent.parent / "data" / "startup_validator.db"
_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_ENGINE = create_engine(
    f"sqlite:///{_DB_PATH}",
    connect_args={"check_same_thread": False},
    echo=False,
)
_SessionLocal = sessionmaker(bind=_ENGINE, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    pass


# ─── ORM Models ───────────────────────────────────────────────────────────────

class AnalysisRecord(Base):
    """Stores each startup idea analysis result."""
    __tablename__ = "analysis_records"

    id = Column(Integer, primary_key=True, index=True)
    idea = Column(String(1000), nullable=False)
    category = Column(String(100))
    target_market = Column(String(200))

    viability_score = Column(Float)
    viability_label = Column(String(20))
    sentiment_label = Column(String(20))
    sentiment_polarity = Column(Float)
    market_saturation = Column(Float)
    trend_score = Column(Float)

    top_keywords = Column(Text)        # JSON list
    predictions_json = Column(Text)    # JSON list of ML predictions
    insights_json = Column(Text)       # JSON list of insights
    suggestions_json = Column(Text)    # JSON list of strings

    signals_count = Column(Integer, default=0)
    processing_time = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_category", "category"),
        Index("ix_viability", "viability_label"),
        Index("ix_created_at", "created_at"),
    )


class MarketSignalRecord(Base):
    """Stores scraped market signals for each analysis."""
    __tablename__ = "market_signals"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, nullable=False, index=True)
    source = Column(String(100))
    title = Column(String(500))
    snippet = Column(Text)
    sentiment = Column(String(20))
    url = Column(String(1000))
    created_at = Column(DateTime, default=datetime.utcnow)


class FeedbackRecord(Base):
    """User feedback on prediction quality for model retraining."""
    __tablename__ = "feedback_records"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, nullable=True, index=True)
    idea = Column(String(1000))
    helpful = Column(Boolean, nullable=False)
    predicted_viable = Column(Boolean)
    actual_viable = Column(Boolean, nullable=True)
    keyword_relevance = Column(Float)
    sentiment_polarity = Column(Float)
    market_saturation = Column(Float)
    trend_score = Column(Float)
    target_clarity = Column(Float)
    usp_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)


# Create tables
Base.metadata.create_all(bind=_ENGINE)


# ─── CRUD Operations ──────────────────────────────────────────────────────────

def get_db() -> Session:
    """Yield a database session (to be used as FastAPI dependency)."""
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


def save_analysis(db: Session, analysis_data: dict, signals: list) -> AnalysisRecord:
    """Persist a full analysis result to the database."""
    try:
        record = AnalysisRecord(
            idea=analysis_data.get("idea", ""),
            category=analysis_data.get("category", ""),
            target_market=analysis_data.get("target_market"),
            viability_score=analysis_data.get("viability_score"),
            viability_label=analysis_data.get("viability_label"),
            sentiment_label=analysis_data.get("sentiment_label"),
            sentiment_polarity=analysis_data.get("sentiment_polarity"),
            market_saturation=analysis_data.get("market_saturation"),
            trend_score=analysis_data.get("trend_score"),
            top_keywords=json.dumps(analysis_data.get("top_keywords", [])),
            predictions_json=json.dumps(analysis_data.get("predictions", [])),
            insights_json=json.dumps(analysis_data.get("insights", [])),
            suggestions_json=json.dumps(analysis_data.get("suggestions", [])),
            signals_count=len(signals),
            processing_time=analysis_data.get("processing_time", 0),
        )
        db.add(record)
        db.flush()  # get the ID

        for sig in signals:
            sig_rec = MarketSignalRecord(
                analysis_id=record.id,
                source=sig.source,
                title=sig.title,
                snippet=sig.snippet,
                sentiment=sig.sentiment,
                url=sig.url,
            )
            db.add(sig_rec)

        db.commit()
        db.refresh(record)
        return record
    except Exception as exc:
        db.rollback()
        logger.error("DB save failed: %s", exc)
        raise


def get_analysis_history(db: Session, limit: int = 50, offset: int = 0) -> List[AnalysisRecord]:
    """Return paginated list of past analyses."""
    return (
        db.query(AnalysisRecord)
        .order_by(AnalysisRecord.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def get_dashboard_stats(db: Session) -> dict:
    """Aggregate statistics for the Power BI / dashboard export."""
    from sqlalchemy import func

    total = db.query(func.count(AnalysisRecord.id)).scalar() or 0
    avg_viability = db.query(func.avg(AnalysisRecord.viability_score)).scalar() or 0
    viable_count = (
        db.query(func.count(AnalysisRecord.id))
        .filter(AnalysisRecord.viability_label == "Viable")
        .scalar() or 0
    )
    by_category = (
        db.query(AnalysisRecord.category, func.count(AnalysisRecord.id))
        .group_by(AnalysisRecord.category)
        .all()
    )
    by_sentiment = (
        db.query(AnalysisRecord.sentiment_label, func.count(AnalysisRecord.id))
        .group_by(AnalysisRecord.sentiment_label)
        .all()
    )

    feedback_total = db.query(func.count(FeedbackRecord.id)).scalar() or 0
    feedback_positive = (
        db.query(func.count(FeedbackRecord.id))
        .filter(FeedbackRecord.helpful == True)  # noqa: E712
        .scalar() or 0
    )

    return {
        "total_analyses": total,
        "average_viability_score": round(float(avg_viability), 2),
        "viable_count": viable_count,
        "not_viable_count": total - viable_count,
        "viability_rate_pct": round(viable_count / total * 100, 2) if total else 0,
        "by_category": {cat: cnt for cat, cnt in by_category},
        "by_sentiment": {sent: cnt for sent, cnt in by_sentiment},
        "feedback_total": feedback_total,
        "feedback_helpful_rate": round(feedback_positive / feedback_total * 100, 2) if feedback_total else 0,
    }


def save_feedback(
    db: Session,
    *,
    analysis_id: Optional[int],
    idea: str,
    helpful: bool,
    predicted_viable: bool,
    actual_viable: Optional[bool],
    features: dict,
) -> FeedbackRecord:
    record = FeedbackRecord(
        analysis_id=analysis_id,
        idea=idea[:1000],
        helpful=helpful,
        predicted_viable=predicted_viable,
        actual_viable=actual_viable,
        keyword_relevance=features.get("keyword_relevance"),
        sentiment_polarity=features.get("sentiment_polarity"),
        market_saturation=features.get("market_saturation"),
        trend_score=features.get("trend_score"),
        target_clarity=features.get("target_clarity"),
        usp_score=features.get("usp_score"),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_feedback_for_training() -> list:
    """Export feedback rows as dicts for ML retraining."""
    db = _SessionLocal()
    try:
        rows = db.query(FeedbackRecord).order_by(FeedbackRecord.created_at.desc()).limit(500).all()
        result = []
        for r in rows:
            if r.actual_viable is None:
                label = 1 if r.helpful and r.predicted_viable else (0 if not r.helpful else int(r.predicted_viable))
            else:
                label = int(r.actual_viable)
            result.append({
                "keyword_relevance": r.keyword_relevance or 0.5,
                "sentiment_polarity": r.sentiment_polarity or 0.0,
                "market_saturation": (r.market_saturation or 50) / 100.0,
                "trend_score": (r.trend_score or 50) / 100.0,
                "target_clarity": r.target_clarity or 0.5,
                "usp_score": r.usp_score or 0.5,
                "viable": label,
            })
        return result
    finally:
        db.close()
