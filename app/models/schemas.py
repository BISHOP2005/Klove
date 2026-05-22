"""
Pydantic schemas for request/response validation.
Defines all input/output models for the FastAPI endpoints.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any
from enum import Enum


class CategoryEnum(str, Enum):
    """Valid startup categories."""
    HEALTH_FITNESS = "Health & Fitness"
    EDTECH = "EdTech"
    FINTECH = "FinTech"
    ECOMMERCE = "E-Commerce"
    SAAS = "SaaS"
    AI_ML = "AI/ML"
    SUSTAINABILITY = "Sustainability"
    SOCIAL = "Social"
    LOGISTICS = "Logistics"
    OTHER = "Other"


# ─── Request Schemas ──────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    """User feedback for prediction quality and retraining."""
    analysis_id: Optional[int] = Field(None, description="ID from a prior /analyze-idea response")
    idea: str = Field(..., min_length=5, max_length=1000)
    helpful: bool = Field(..., description="Was the prediction useful?")
    predicted_viable: bool = Field(..., description="What the model predicted")
    actual_viable: Optional[bool] = Field(None, description="Ground truth if known")


class IdeaRequest(BaseModel):
    """Input model for analyzing a startup idea."""
    idea: str = Field(
        ...,
        min_length=10,
        max_length=1000,
        description="The startup idea to analyze",
        examples=["AI-based fitness coach for home workouts"]
    )
    use_cache: bool = Field(default=True, description="Return cached analysis if fresh")
    category: Optional[CategoryEnum] = Field(
        None,
        description="Optional startup category (auto-detected if not provided)"
    )
    target_market: Optional[str] = Field(
        None,
        max_length=200,
        description="Target market or audience",
        examples=["Young professionals aged 25-35"]
    )

    @field_validator("idea")
    @classmethod
    def idea_must_not_be_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Idea cannot be blank.")
        return stripped


class SimilarStartupsRequest(BaseModel):
    """Input model for fetching similar startups."""
    idea: str = Field(..., min_length=5, max_length=500)
    limit: int = Field(default=5, ge=1, le=20)


class SentimentRequest(BaseModel):
    """Input model for standalone sentiment analysis."""
    text: str = Field(..., min_length=5, max_length=5000)


# ─── Response Sub-models ──────────────────────────────────────────────────────

class KeywordScore(BaseModel):
    keyword: str
    score: float
    frequency: int


class SentimentDetail(BaseModel):
    label: str          # Positive / Negative / Neutral
    polarity: float     # -1.0 to 1.0
    subjectivity: float # 0.0 to 1.0
    confidence: float   # 0.0 to 1.0


class MarketSignal(BaseModel):
    source: str
    title: str
    snippet: str
    sentiment: str
    url: Optional[str] = None


class MLPrediction(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_name: str
    viability_score: float      # 0-100
    label: str                   # Viable / Not Viable
    confidence: float            # 0-1
    feature_importances: Optional[Dict[str, float]] = None


class InsightItem(BaseModel):
    type: str           # warning / opportunity / suggestion
    message: str


# ─── Response Schemas ─────────────────────────────────────────────────────────

class AnalysisResponse(BaseModel):
    """Full analysis response for /analyze-idea."""
    idea: str
    category: str
    target_market: Optional[str]

    # Viability
    viability_score: float = Field(..., ge=0, le=100, description="Overall viability score 0–100")
    viability_label: str                # Viable / Borderline / Not Viable

    # Sentiment
    sentiment: SentimentDetail

    # Market
    market_saturation: float = Field(..., ge=0, le=100, description="Market saturation index 0–100")
    market_saturation_label: str        # Low / Medium / High / Very High
    trend_score: float = Field(..., ge=0, le=100, description="Trend relevance score 0–100")

    # NLP
    top_keywords: List[KeywordScore]
    semantic_keywords: List[KeywordScore] = Field(default_factory=list, description="RAKE-extracted keywords")
    topics: List[str] = Field(default_factory=list, description="LDA topic labels")
    tfidf_features: List[str]
    embedding_available: bool = False

    # ML ensemble
    predictions: List[MLPrediction]

    # Signals
    market_signals: List[MarketSignal]

    # Insights
    insights: List[InsightItem]
    suggestions: List[str]

    # Meta
    processing_time_seconds: float
    cache_hit: bool = False


class SimilarStartup(BaseModel):
    name: str
    description: str
    category: str
    similarity_score: float
    sentiment: str
    source: str


class SimilarStartupsResponse(BaseModel):
    idea: str
    similar_startups: List[SimilarStartup]
    total_found: int


class SentimentResponse(BaseModel):
    text: str
    sentiment: SentimentDetail
    keywords: List[KeywordScore]


class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: bool
    message: str
