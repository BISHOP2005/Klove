# 🚀 AI Startup Idea Validator
### Market Intelligence Engine for Predicting Startup Viability using NLP, Web Intelligence & Machine Learning

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [System Architecture](#-system-architecture)
3. [Tech Stack](#-tech-stack)
4. [Project Structure](#-project-structure)
5. [Installation & Setup](#-installation--setup)
6. [Running the Application](#-running-the-application)
7. [API Endpoints](#-api-endpoints)
8. [ML Model Details](#-ml-model-details)
9. [Power BI Integration](#-power-bi-integration)
10. [Sample Workflow](#-sample-workflow)
11. [Testing](#-testing)
12. [EDA & Visualization](#-eda--visualization)

---

## 🧠 Project Overview

A full end-to-end AI-powered platform that evaluates startup ideas by combining:

- **Natural Language Processing** — TF-IDF vectorization, keyword extraction, sentiment analysis
- **Web Intelligence** — Real-time scraping from Reddit, Product Hunt, and DuckDuckGo
- **Machine Learning** — Ensemble of Logistic Regression, Decision Tree, and KNN classifiers
- **Explainable AI** — Actionable insights and business suggestions beyond raw scores
- **REST API** — FastAPI backend with async support and Swagger UI
- **Data Persistence** — SQLite storage with CSV export for Power BI dashboards

---

## 🧩 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     USER INPUT (FastAPI)                        │
│           POST /analyze-idea → { "idea": "..." }                │
└─────────────────────┬───────────────────────────────────────────┘
                      │
          ┌───────────▼────────────┐
          │   1. NLP PIPELINE      │
          │  • Text cleaning        │
          │  • Tokenization         │
          │  • Lemmatization        │
          │  • TF-IDF Vectorization │
          │  • Sentiment Analysis   │
          │  • Trend Scoring        │
          └───────────┬────────────┘
                      │
          ┌───────────▼────────────┐
          │  2. WEB INTELLIGENCE   │
          │  • Reddit scraping      │
          │  • Product Hunt         │
          │  • DuckDuckGo News      │
          │  • Market saturation    │
          └───────────┬────────────┘
                      │
          ┌───────────▼────────────┐
          │  3. FEATURE ENGINEERING│
          │  • Keyword relevance    │
          │  • Sentiment polarity   │
          │  • Market saturation    │
          │  • Trend score          │
          │  • Target clarity       │
          │  • USP score            │
          └───────────┬────────────┘
                      │
          ┌───────────▼────────────┐
          │  4. ML ENSEMBLE        │
          │  • Logistic Regression  │
          │  • Decision Tree        │
          │  • K-Nearest Neighbors  │
          │  • Weighted ensemble    │
          └───────────┬────────────┘
                      │
          ┌───────────▼────────────┐
          │  5. INSIGHT ENGINE     │
          │  • Actionable insights  │
          │  • Business suggestions │
          │  • Category-specific    │
          └───────────┬────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────────┐
│                  RESPONSE + PERSISTENCE                          │
│   Viability Score │ Sentiment │ Signals │ Insights │ Suggestions │
│                        SQLite DB → Power BI CSV export           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **API Framework** | FastAPI + Uvicorn + Pydantic v2 |
| **NLP** | NLTK, TextBlob, scikit-learn TF-IDF |
| **ML Models** | Logistic Regression, Decision Tree, KNN (scikit-learn) |
| **Web Scraping** | Requests + BeautifulSoup4 (lxml parser) |
| **Data Processing** | Pandas, NumPy |
| **Persistence** | SQLite via SQLAlchemy ORM |
| **Visualization** | Matplotlib (EDA), Power BI (dashboards) |
| **Testing** | pytest |
| **Language** | Python 3.10+ |

---

## 📁 Project Structure

```
Klove/
├── app/
│   ├── main.py                  # FastAPI app entry point, middleware, lifespan
│   ├── models/
│   │   └── schemas.py           # Pydantic request/response models
│   ├── routers/
│   │   └── analysis.py          # All API route handlers
│   ├── services/
│   │   ├── nlp_engine.py        # NLP: tokenization, TF-IDF, sentiment, trends
│   │   ├── scraper.py           # Web scraping: Reddit, Product Hunt, DDG
│   │   ├── analyzer.py          # Pipeline orchestrator
│   │   ├── insight_engine.py    # Insight & suggestion generator
│   │   └── database.py          # SQLAlchemy ORM + CRUD operations
│   └── ml/
│       └── predictor.py         # ML models: training, inference, ensemble
│
├── tests/
│   └── test_pipeline.py         # pytest test suite (NLP + ML + insights)
│
├── train_models.py              # Standalone model training script
├── demo.py                      # End-to-end demo (no server required)
├── eda_analysis.py              # EDA plots: distributions, heatmap, metrics
├── export_powerbi.py            # Export SQLite → CSV for Power BI
├── run.py                       # Uvicorn server entry point
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment config template
│
├── models_store/                # Auto-created: persisted ML model .pkl files
├── data/                        # Auto-created: SQLite database
├── eda_outputs/                 # Auto-created: EDA plots (PNG)
└── powerbi_exports/             # Auto-created: Power BI CSV files
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10 or higher
- pip

### 1. Clone / Navigate to Project
```bash
cd d:\MyProjects\Klove
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Mac/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data (auto-handled, but can be run manually)
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 5. Train ML Models (one-time setup)
```bash
python train_models.py
```
Expected output:
```
📊 Logistic Regression  → Accuracy: 0.80 | CV: 0.79 ± 0.02
📊 Decision Tree        → Accuracy: 0.78 | CV: 0.77 ± 0.03
📊 KNN                  → Accuracy: 0.76 | CV: 0.75 ± 0.02
✅ All models trained and persisted to models_store/
```

---

## 🚀 Running the Application

### Start the API Server
```bash
python run.py
```
The server starts at: **http://localhost:8000**

### Swagger UI (Interactive API Testing)
Open in browser: **http://localhost:8000/docs**

### ReDoc Documentation
Open in browser: **http://localhost:8000/redoc**

---

## 📡 API Endpoints

### `POST /analyze-idea`
Full pipeline analysis of a startup idea.

**Request:**
```json
{
  "idea": "AI-based fitness coach for home workouts with personalized plans",
  "category": "Health & Fitness",
  "target_market": "Young professionals aged 25-35"
}
```

**Response:**
```json
{
  "idea": "AI-based fitness coach for home workouts...",
  "category": "Health & Fitness",
  "viability_score": 72.5,
  "viability_label": "Viable",
  "sentiment": {
    "label": "Positive",
    "polarity": 0.35,
    "subjectivity": 0.48,
    "confidence": 0.83
  },
  "market_saturation": 52.1,
  "market_saturation_label": "High",
  "trend_score": 78.3,
  "top_keywords": [
    { "keyword": "fitness", "score": 0.312, "frequency": 1 },
    { "keyword": "personalized", "score": 0.287, "frequency": 1 }
  ],
  "predictions": [
    { "model_name": "Logistic Regression", "viability_score": 74.2, "label": "Viable", "confidence": 0.74 },
    { "model_name": "Decision Tree", "viability_score": 71.0, "label": "Viable", "confidence": 0.71 },
    { "model_name": "KNN", "viability_score": 69.8, "label": "Viable", "confidence": 0.70 }
  ],
  "market_signals": [...],
  "insights": [...],
  "suggestions": [...],
  "processing_time_seconds": 3.24
}
```

### `POST /get-similar-startups`
```json
{ "idea": "AI fitness coach app", "limit": 5 }
```

### `POST /sentiment-score`
```json
{ "text": "This is a revolutionary approach to personalized health coaching." }
```

### `GET /history?limit=20&offset=0`
Paginated past analyses.

### `GET /dashboard-stats`
Aggregate KPIs for Power BI import.

### `GET /eval-metrics`
ML model accuracy, precision, recall, F1, confusion matrix.

### `GET /health`
System health check.

---

## 🤖 ML Model Details

### Training Data
- **800 synthetic startup profiles** with 6 engineered features
- **Rule-based labeling** mirroring investor logic (weighted composite score)
- **Train/Test split**: 80/20 with stratification
- **Cross-validation**: 5-fold StratifiedKFold

### Features
| Feature | Description | Range |
|---|---|---|
| `keyword_relevance` | TF-IDF score of top keyword | 0–1 |
| `sentiment_polarity` | TextBlob polarity of idea text | -1 to 1 |
| `market_saturation` | Crowdedness of the market | 0–1 |
| `trend_score` | Alignment with macro trends | 0–1 |
| `target_clarity` | Specificity of target market | 0–1 |
| `usp_score` | Uniqueness/differentiation factor | 0–1 |

### Ensemble Weights
| Model | Weight |
|---|---|
| Logistic Regression | 40% |
| Decision Tree | 35% |
| KNN | 25% |

### Viability Labels
| Score Range | Label |
|---|---|
| ≥ 65 | ✅ Viable |
| 40–64 | ⚠️ Borderline |
| < 40 | ❌ Not Viable |

---

## 📊 Power BI Integration

### Step 1: Export Data
```bash
python export_powerbi.py
```

### Step 2: Import to Power BI
1. Open **Power BI Desktop**
2. **Home → Get Data → Text/CSV**
3. Import each file from `powerbi_exports/`:
   - `analyses_summary.csv` — main fact table
   - `market_signals.csv` — scraped signals
   - `model_metrics.csv` — ML performance
   - `category_breakdown.csv` — category stats

### Step 3: Build Relationships
- `market_signals.analysis_id` → `analyses_summary.id`

### Suggested Visuals
- **Gauge**: Average viability score
- **Donut**: Viable vs Not-Viable ratio
- **Bar Chart**: Viability score by category
- **Line Chart**: Viability trend over time
- **Stacked Bar**: Sentiment breakdown by category
- **Matrix**: Model accuracy comparison (Precision / Recall / F1)
- **Table**: Top ideas with all scores

---

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test class
python -m pytest tests/test_pipeline.py::TestNLPEngine -v
python -m pytest tests/test_pipeline.py::TestMLPredictor -v
python -m pytest tests/test_pipeline.py::TestInsightEngine -v
python -m pytest tests/test_pipeline.py::TestFullPipeline -v
```

---

## 📈 EDA & Visualization

```bash
python eda_analysis.py
```

Generates in `eda_outputs/`:
1. `01_feature_distributions.png` — Histograms of all 6 features
2. `02_correlation_heatmap.png` — Feature correlation matrix
3. `03_model_comparison.png` — ML model metrics bar chart + class balance
4. `04_feature_importance.png` — DT importances + LR coefficients

---

## 🎯 Sample Workflow

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (one-time)
python train_models.py

# 3. Run the demo (no server needed)
python demo.py

# 4. Start the API server
python run.py

# 5. Open Swagger UI in browser
# → http://localhost:8000/docs

# 6. Run tests
python -m pytest tests/ -v

# 7. Generate EDA plots
python eda_analysis.py

# 8. Export for Power BI
python export_powerbi.py
```

---

## 🔮 Future Enhancements

- [ ] Deep Learning (BERT/RoBERTa for sentiment)
- [ ] Real-time Google Trends API integration
- [ ] Twitter/X API for social signal extraction
- [ ] Recommendation engine for business strategy
- [ ] User feedback loop for online model improvement
- [ ] Docker containerization
- [ ] React/Next.js frontend dashboard

---

## 📄 License
MIT License — Free for academic and personal use.
