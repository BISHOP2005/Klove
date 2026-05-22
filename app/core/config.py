"""
app/core/config.py — Centralized settings management via pydantic-settings.

All configuration is driven by environment variables or a .env file.
Provides validated, typed settings across the entire application.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Application ──────────────────────────────────────────────────────────
    APP_NAME: str = "AI Startup Idea Validator"
    VERSION: str = "2.0.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "development"  # development | staging | production

    # ── Security ─────────────────────────────────────────────────────────────
    # Set API_KEY_ENABLED=true in production and provide a strong API_KEY
    API_KEY_ENABLED: bool = False
    API_KEY: str = "dev-secret-key-change-in-production"

    # ── Rate Limiting ─────────────────────────────────────────────────────────
    RATE_LIMIT_ANALYZE: str = "10/minute"      # analyze-idea endpoint
    RATE_LIMIT_GENERAL: str = "60/minute"       # all other endpoints
    RATE_LIMIT_ENABLED: bool = True

    # ── Cache ─────────────────────────────────────────────────────────────────
    # Redis is optional — falls back to in-memory TTL cache if unavailable
    USE_REDIS: bool = False
    REDIS_URL: str = "redis://localhost:6379"
    CACHE_TTL_SECONDS: int = 3600          # 1h — full analysis results
    CACHE_SCRAPER_TTL: int = 1800          # 30min — raw scraped data
    CACHE_NLP_TTL: int = 7200             # 2h — NLP feature results

    # ── Scraper ───────────────────────────────────────────────────────────────
    SCRAPER_TIMEOUT: int = 10
    SCRAPER_MAX_RETRIES: int = 3
    SCRAPER_DELAY_MIN: float = 0.3
    SCRAPER_DELAY_MAX: float = 0.8

    # ── NLP ───────────────────────────────────────────────────────────────────
    USE_SENTENCE_TRANSFORMERS: bool = True
    SBERT_MODEL: str = "all-MiniLM-L6-v2"
    LDA_N_TOPICS: int = 5

    # ── ML ────────────────────────────────────────────────────────────────────
    MODEL_RETRAIN_THRESHOLD: int = 50      # auto-retrain after N feedback items
    GRID_SEARCH_CV_FOLDS: int = 5

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"   # json | text


# Global singleton
settings = Settings()
