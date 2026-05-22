"""
Core analysis orchestrator — async scraping, semantic NLP, caching, ML ensemble.
"""

import time
import logging
from typing import Optional

from app.core.cache import cache, analysis_cache_key
from app.core.config import settings
from app.core.security import sanitize_input
from app.models.schemas import (
    IdeaRequest, AnalysisResponse, SentimentDetail,
    SimilarStartup, SimilarStartupsResponse,
    SentimentResponse, KeywordScore,
)
from app.services.nlp_engine import (
    analyze_sentiment, extract_keywords, get_tfidf_features,
    compute_trend_score, detect_category,
)
from app.services.nlp_semantic import (
    get_semantic_analysis,
    cosine_similarity_score,
    extract_rake_keywords,
)
from app.services.scraper_async import fetch_market_signals_async
from app.services.scraper import compute_market_saturation
from app.ml.predictor import (
    model_store, build_feature_vector, run_predictions,
    ensemble_score, get_viability_label,
)
from app.services.insight_engine import generate_insights

logger = logging.getLogger(__name__)


def _estimate_usp_score(idea: str, keywords: list) -> float:
    word_count = len(idea.split())
    diversity = len(set(kw.keyword for kw in keywords)) / max(len(keywords), 1)
    length_score = min(word_count / 30.0, 1.0)
    return round((length_score * 0.5 + diversity * 0.5), 4)


def _estimate_target_clarity(idea: str, target_market: Optional[str]) -> float:
    if target_market and len(target_market.strip()) > 10:
        return min(1.0, len(target_market.strip()) / 100.0 + 0.5)
    signals = ["for", "targeting", "users", "professionals", "students", "seniors", "small business", "enterprise"]
    hit = sum(1 for s in signals if s in idea.lower())
    return round(min(1.0, 0.3 + hit * 0.1), 4)


async def analyze_idea(request: IdeaRequest) -> AnalysisResponse:
    """Full async analysis pipeline with optional result caching."""
    start = time.time()
    idea = sanitize_input(request.idea, max_length=1000)
    category_key = request.category.value if request.category else "auto"
    cache_key = analysis_cache_key(idea, category_key)

    if request.use_cache:
        cached = await cache.get(cache_key)
        if cached is not None:
            logger.info("Analysis cache HIT")
            resp = AnalysisResponse(**cached)
            resp.cache_hit = True
            return resp

    logger.info("Analyzing idea: %s", idea[:80])

    sentiment = analyze_sentiment(idea)
    keywords = extract_keywords(idea, top_n=10)
    tfidf_features = get_tfidf_features(idea, top_n=15)
    trend_score = compute_trend_score(idea)

    semantic = await get_semantic_analysis(idea)
    semantic_keywords = [
        KeywordScore(**k) for k in semantic.get("rake_keywords", [])
    ]
    if not semantic_keywords:
        semantic_keywords = extract_rake_keywords(idea, top_n=8)
    topics = semantic.get("topics", [])

    category = request.category.value if request.category else detect_category(idea)

    market_signals = await fetch_market_signals_async(idea, limit_per_source=3)
    market_saturation = compute_market_saturation(market_signals, idea)

    keyword_relevance = keywords[0].score if keywords else 0.3
    usp_score = _estimate_usp_score(idea, keywords)
    target_clarity = _estimate_target_clarity(idea, request.target_market)

    feature_vector = build_feature_vector(
        keyword_relevance=keyword_relevance,
        sentiment_polarity=sentiment.polarity,
        market_saturation=market_saturation,
        trend_score=trend_score,
        target_clarity=target_clarity,
        usp_score=usp_score,
    )

    if not model_store.is_ready:
        model_store.initialize()

    predictions = run_predictions(feature_vector)
    viability_score = ensemble_score(predictions)
    viability_label = get_viability_label(viability_score)

    if market_saturation >= 70:
        sat_label = "Very High"
    elif market_saturation >= 50:
        sat_label = "High"
    elif market_saturation >= 30:
        sat_label = "Medium"
    else:
        sat_label = "Low"

    top_kw_strings = [kw.keyword for kw in keywords]
    insights, suggestions = generate_insights(
        viability_score=viability_score,
        sentiment=sentiment,
        market_saturation=market_saturation,
        trend_score=trend_score,
        category=category,
        top_keywords=top_kw_strings,
    )

    elapsed = round(time.time() - start, 3)
    logger.info(
        "Analysis complete in %.2fs — viability: %.1f%% (%s)",
        elapsed, viability_score, viability_label,
    )

    result = AnalysisResponse(
        idea=idea,
        category=category,
        target_market=request.target_market,
        viability_score=viability_score,
        viability_label=viability_label,
        sentiment=sentiment,
        market_saturation=market_saturation,
        market_saturation_label=sat_label,
        trend_score=trend_score,
        top_keywords=keywords,
        semantic_keywords=semantic_keywords,
        topics=topics,
        tfidf_features=tfidf_features,
        embedding_available=semantic.get("embedding_available", False),
        predictions=predictions,
        market_signals=market_signals,
        insights=insights,
        suggestions=suggestions,
        processing_time_seconds=elapsed,
        cache_hit=False,
    )

    if request.use_cache:
        await cache.set(
            cache_key,
            result.model_dump(),
            ttl=settings.CACHE_TTL_SECONDS,
        )

    return result


async def get_similar_startups(idea: str, limit: int = 5) -> SimilarStartupsResponse:
    """Fetch similar startups using semantic cosine similarity."""
    idea = sanitize_input(idea, max_length=500)
    signals = await fetch_market_signals_async(idea, limit_per_source=4)

    similar: list = []
    for sig in signals[: limit * 2]:
        text = f"{sig.title} {sig.snippet}"
        similarity = cosine_similarity_score(idea, text)

        similar.append(SimilarStartup(
            name=sig.title[:80],
            description=sig.snippet[:200],
            category=detect_category(text),
            similarity_score=similarity,
            sentiment=sig.sentiment,
            source=sig.source,
        ))

    similar.sort(key=lambda x: x.similarity_score, reverse=True)

    return SimilarStartupsResponse(
        idea=idea,
        similar_startups=similar[:limit],
        total_found=min(len(similar), limit),
    )


async def get_sentiment_score(text: str) -> SentimentResponse:
    text = sanitize_input(text, max_length=5000)
    sentiment = analyze_sentiment(text)
    keywords = extract_keywords(text, top_n=8)
    return SentimentResponse(text=text, sentiment=sentiment, keywords=keywords)
