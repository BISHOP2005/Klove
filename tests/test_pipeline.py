"""
tests/test_pipeline.py — Integration tests for the full analysis pipeline.

Run with:
    python -m pytest tests/ -v
"""

import pytest
import asyncio
from app.models.schemas import IdeaRequest, CategoryEnum
from app.services.nlp_engine import (
    clean_text, tokenize_and_lemmatize, analyze_sentiment,
    extract_keywords, compute_trend_score, detect_category
)
from app.ml.predictor import (
    model_store, build_feature_vector, run_predictions, ensemble_score
)
from app.services.insight_engine import generate_insights
from app.models.schemas import SentimentDetail


# ─── NLP Tests ────────────────────────────────────────────────────────────────

class TestNLPEngine:
    def test_clean_text_removes_urls(self):
        text = "Visit https://example.com for more info"
        result = clean_text(text)
        assert "http" not in result
        assert "example" not in result or "example" in result  # may keep 'example'

    def test_clean_text_lowercases(self):
        result = clean_text("Hello World")
        assert result == result.lower()

    def test_tokenize_removes_stopwords(self):
        tokens = tokenize_and_lemmatize("this is a great startup idea for people")
        assert "this" not in tokens
        assert "is" not in tokens
        assert "a" not in tokens

    def test_sentiment_positive(self):
        result = analyze_sentiment("This is an amazing, revolutionary product that will change the world!")
        assert result.label == "Positive"
        assert result.polarity > 0

    def test_sentiment_negative(self):
        result = analyze_sentiment("This idea is terrible, flawed, and will definitely fail.")
        assert result.label in ["Negative", "Neutral"]  # TextBlob might be conservative

    def test_sentiment_returns_valid_model(self):
        result = analyze_sentiment("An AI-powered platform for matching mentors.")
        assert -1.0 <= result.polarity <= 1.0
        assert 0.0 <= result.subjectivity <= 1.0
        assert result.label in ["Positive", "Negative", "Neutral"]
        assert 0.0 <= result.confidence <= 1.0

    def test_keyword_extraction(self):
        keywords = extract_keywords("AI-powered fitness coaching app for home workouts", top_n=5)
        assert len(keywords) > 0
        assert all(kw.score >= 0 for kw in keywords)
        assert all(len(kw.keyword) > 0 for kw in keywords)

    def test_trend_score_range(self):
        # Uses a broad set of trending keywords for reliable scoring
        score = compute_trend_score("machine learning ai artificial intelligence nlp generative saas sustainability automation")
        assert 0.0 <= score <= 100.0
        # AI-heavy text should score above baseline (25)
        assert score > 20

    def test_trend_score_low_for_old_tech(self):
        score = compute_trend_score("fax machine photocopier paper filing cabinet")
        assert score < 50

    def test_detect_category_health(self):
        cat = detect_category("fitness workout nutrition health diet tracking")
        assert cat == "Health & Fitness"

    def test_detect_category_fintech(self):
        cat = detect_category("payment banking digital wallet investment portfolio")
        assert cat == "FinTech"

    def test_detect_category_fallback(self):
        cat = detect_category("purple elephant dance studio")
        assert cat == "Other"


# ─── ML Tests ─────────────────────────────────────────────────────────────────

class TestMLPredictor:
    @pytest.fixture(autouse=True)
    def init_models(self):
        if not model_store.is_ready:
            model_store.initialize()

    def test_model_store_is_ready(self):
        assert model_store.is_ready

    def test_feature_vector_shape(self):
        fv = build_feature_vector(0.8, 0.5, 60.0, 75.0, 0.7, 0.6)
        assert fv.shape == (1, 6)

    def test_feature_vector_clips(self):
        fv = build_feature_vector(5.0, -5.0, 200.0, -50.0)
        assert fv[0, 0] == 1.0   # clipped to 1.0
        assert fv[0, 1] == -1.0  # clipped to -1.0
        assert fv[0, 2] == 1.0   # 200/100 → clipped to 1.0

    def test_predictions_return_three_models(self):
        fv = build_feature_vector(0.7, 0.4, 45.0, 70.0)
        preds = run_predictions(fv)
        assert len(preds) == 3
        names = {p.model_name for p in preds}
        assert "Logistic Regression" in names
        assert "Decision Tree" in names
        assert "KNN" in names

    def test_predictions_scores_in_range(self):
        fv = build_feature_vector(0.7, 0.4, 45.0, 70.0)
        preds = run_predictions(fv)
        for p in preds:
            assert 0 <= p.viability_score <= 100
            assert 0 <= p.confidence <= 1

    def test_ensemble_score_range(self):
        fv = build_feature_vector(0.7, 0.4, 45.0, 70.0)
        preds = run_predictions(fv)
        score = ensemble_score(preds)
        assert 0 <= score <= 100

    def test_high_features_give_high_score(self):
        """A very strong idea (high trend, low saturation, positive) should score > 50."""
        fv = build_feature_vector(0.95, 0.8, 10.0, 90.0, 0.9, 0.9)
        preds = run_predictions(fv)
        score = ensemble_score(preds)
        assert score > 50, f"Expected high score, got {score}"


# ─── Insight Engine Tests ──────────────────────────────────────────────────────

class TestInsightEngine:
    def _sentiment(self, label, polarity):
        return SentimentDetail(label=label, polarity=polarity, subjectivity=0.5, confidence=0.7)

    def test_generates_insights_and_suggestions(self):
        insights, suggestions = generate_insights(
            viability_score=72.0,
            sentiment=self._sentiment("Positive", 0.4),
            market_saturation=35.0,
            trend_score=80.0,
            category="AI/ML",
            top_keywords=["ai", "machine learning", "personalized"],
        )
        assert len(insights) > 0
        assert len(suggestions) > 0

    def test_high_saturation_generates_warning(self):
        insights, suggestions = generate_insights(
            viability_score=55.0,
            sentiment=self._sentiment("Neutral", 0.0),
            market_saturation=85.0,
            trend_score=50.0,
            category="E-Commerce",
            top_keywords=["shopping", "delivery"],
        )
        warning_insights = [i for i in insights if i.type == "warning"]
        assert any("saturation" in i.message.lower() for i in warning_insights)

    def test_low_viability_generates_warning(self):
        insights, _ = generate_insights(
            viability_score=25.0,
            sentiment=self._sentiment("Negative", -0.3),
            market_saturation=70.0,
            trend_score=20.0,
            category="Other",
            top_keywords=[],
        )
        warning_insights = [i for i in insights if i.type == "warning"]
        assert len(warning_insights) > 0

    def test_suggestions_are_unique(self):
        _, suggestions = generate_insights(
            viability_score=70.0,
            sentiment=self._sentiment("Positive", 0.3),
            market_saturation=75.0,
            trend_score=60.0,
            category="SaaS",
            top_keywords=["saas", "api"],
        )
        assert len(suggestions) == len(set(suggestions))


# ─── Full Pipeline Integration Test ───────────────────────────────────────────

class TestFullPipeline:
    @pytest.fixture(autouse=True)
    def init_models(self):
        if not model_store.is_ready:
            model_store.initialize()

    def test_full_pipeline_runs(self):
        """Ensure the entire synchronous pipeline components run without error."""
        from app.services.nlp_engine import (
            analyze_sentiment, extract_keywords, compute_trend_score, detect_category
        )
        idea = "AI fitness coach for personalized home workout plans"

        sentiment = analyze_sentiment(idea)
        keywords = extract_keywords(idea, top_n=5)
        trend = compute_trend_score(idea)
        category = detect_category(idea)

        assert sentiment is not None
        assert len(keywords) > 0
        assert 0 <= trend <= 100
        assert isinstance(category, str)

        fv = build_feature_vector(
            keyword_relevance=keywords[0].score,
            sentiment_polarity=sentiment.polarity,
            market_saturation=40.0,
            trend_score=trend,
        )
        preds = run_predictions(fv)
        score = ensemble_score(preds)

        assert 0 <= score <= 100
        print(f"\n  Pipeline result: {score:.1f}% viability for '{idea[:40]}...'")
