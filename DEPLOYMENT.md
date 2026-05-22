# Deployment Guide — AI Startup Idea Validator v2.0

## Updated folder structure

```
Klove/
├── app/
│   ├── core/           # config, cache, security, rate_limit, logging
│   ├── ml/             # predictor, trainer (GridSearch + joblib)
│   ├── models/         # Pydantic schemas
│   ├── routers/        # analysis, metrics, feedback
│   ├── services/       # analyzer, nlp_engine, nlp_semantic, scraper_async
│   └── main.py
├── frontend/           # Dashboard UI → /dashboard
├── tests/              # unit + integration + cache tests
├── data/               # SQLite database
├── models_store/       # joblib pipelines + metrics
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml
├── locustfile.py
└── DEPLOYMENT.md
```

## Quick start (local)

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
copy .env.example .env

python run.py
# API: http://localhost:8000/docs
# Dashboard: http://localhost:8000/dashboard
```

## Docker (API + Redis)

```bash
docker compose up --build
```

Set in `docker-compose.yml` or `.env`:

- `USE_REDIS=true`
- `API_KEY_ENABLED=true` + strong `API_KEY` for production

## Deploy to Render

1. Connect GitHub repo.
2. **New Web Service** → Docker or Python.
3. **Docker**: use repo `Dockerfile`, port `8000`.
4. **Environment**:
   - `USE_REDIS=true` (add Render Redis addon, set `REDIS_URL`)
   - `API_KEY_ENABLED=true`
   - `LOG_FORMAT=json`
   - `ENVIRONMENT=production`
5. Health check path: `/health`

## Deploy to Railway

1. New project from GitHub.
2. Add **Redis** plugin; link `REDIS_URL`.
3. Set start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Same env vars as Render.

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) runs on push/PR:

- `pytest` with coverage
- Docker image build on push to main

## API authentication

When `API_KEY_ENABLED=true`, send header on protected routes:

```
X-API-Key: your-secret-key
```

Public: `/`, `/health`, `/docs`, `/metrics/prometheus`

## Sample responses

### `POST /analyze-idea`

```json
{
  "idea": "AI fitness coach for personalized home workouts",
  "category": "Health & Fitness",
  "viability_score": 72.5,
  "viability_label": "Viable",
  "sentiment": { "label": "Positive", "polarity": 0.35, "subjectivity": 0.48, "confidence": 0.83 },
  "market_saturation": 52.1,
  "market_saturation_label": "High",
  "trend_score": 78.3,
  "top_keywords": [{ "keyword": "fitness", "score": 0.31, "frequency": 1 }],
  "semantic_keywords": [{ "keyword": "personalized home workouts", "score": 0.42, "frequency": 1 }],
  "topics": ["Topic 1: fitness, workout, coach"],
  "embedding_available": true,
  "predictions": [
    { "model_name": "Logistic Regression", "viability_score": 74.2, "label": "Viable", "confidence": 0.74 }
  ],
  "market_signals": [{ "source": "Reddit r/startups", "title": "...", "snippet": "...", "sentiment": "Positive" }],
  "insights": [{ "type": "opportunity", "message": "Strong viability score..." }],
  "suggestions": ["Focus on a niche segment..."],
  "processing_time_seconds": 1.8,
  "cache_hit": false
}
```

### `GET /metrics/live`

```json
{
  "uptime_seconds": 3600,
  "version": "2.0.0",
  "models_loaded": true,
  "cache": { "hits": 42, "misses": 10, "hit_rate": 0.8077, "redis_connected": true },
  "dashboard": { "total_analyses": 120, "average_viability_score": 58.4 }
}
```

## Load testing

```bash
pip install locust
locust -f locustfile.py --host=http://localhost:8000
```

## Performance improvements

| Area | Before | After |
|------|--------|-------|
| Scraping | Sync sequential requests | Async concurrent httpx + cache |
| Retries | None | Tenacity exponential backoff |
| NLP similarity | Word overlap | Sentence-BERT cosine (with fallback) |
| Keywords | TF-IDF only | TF-IDF + RAKE + LDA topics |
| ML | 3 separate pickles | sklearn Pipelines + GridSearchCV + joblib |
| API | Sync blocking scrape in request | Async endpoints + background DB write |
| Cache | None | Redis / in-memory TTL (1h analysis, 30m scrape) |
| Security | Open API | API key + slowapi rate limits + sanitization |

## Observability

- Structured JSON logs: `LOG_FORMAT=json`
- Prometheus: `GET /metrics/prometheus`
- Live dashboard metrics: `GET /metrics/live`
