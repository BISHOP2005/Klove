"""
API integration tests — FastAPI TestClient with mocked scraping.
"""

import pytest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import MarketSignal


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_signals():
    return [
        MarketSignal(
            source="Test",
            title="AI fitness startup",
            snippet="Personalized workout coaching app",
            sentiment="Positive",
            url="https://example.com",
        )
    ]


class TestAPIEndpoints:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_root(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "docs" in r.json()

    @patch("app.services.analyzer.fetch_market_signals_async", new_callable=AsyncMock)
    def test_analyze_idea(self, mock_fetch, client, mock_signals):
        mock_fetch.return_value = mock_signals
        r = client.post(
            "/analyze-idea",
            json={
                "idea": "AI-powered fitness coach for personalized home workouts",
                "category": "Health & Fitness",
                "use_cache": False,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert 0 <= data["viability_score"] <= 100
        assert data["viability_label"] in ("Viable", "Borderline", "Not Viable")
        assert len(data["predictions"]) == 3
        assert "sentiment" in data
        assert "top_keywords" in data

    @patch("app.services.analyzer.fetch_market_signals_async", new_callable=AsyncMock)
    def test_similar_startups(self, mock_fetch, client, mock_signals):
        mock_fetch.return_value = mock_signals
        r = client.post(
            "/get-similar-startups",
            json={"idea": "AI fitness coach", "limit": 3},
        )
        assert r.status_code == 200
        assert "similar_startups" in r.json()

    def test_sentiment_score(self, client):
        r = client.post(
            "/sentiment-score",
            json={"text": "This revolutionary AI platform will transform healthcare."},
        )
        assert r.status_code == 200
        assert r.json()["sentiment"]["label"] in ("Positive", "Negative", "Neutral")

    def test_metrics_live(self, client):
        r = client.get("/metrics/live")
        assert r.status_code == 200
        assert "cache" in r.json()
        assert "uptime_seconds" in r.json()

    def test_feedback(self, client):
        r = client.post(
            "/feedback",
            json={
                "idea": "Test startup idea for feedback loop",
                "helpful": True,
                "predicted_viable": True,
            },
        )
        assert r.status_code == 200
        assert r.json()["status"] == "accepted"

    def test_analyze_validation_error(self, client):
        r = client.post("/analyze-idea", json={"idea": "short"})
        assert r.status_code == 422
