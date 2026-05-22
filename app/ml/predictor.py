"""
Machine Learning Layer — sklearn Pipelines, joblib persistence, ensemble inference.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.models.schemas import MLPrediction

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).parent.parent.parent / "models_store"
_MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Legacy pickle paths (backward compat)
_LR_PATH = _MODEL_DIR / "logistic_regression.pkl"
_DT_PATH = _MODEL_DIR / "decision_tree.pkl"
_KNN_PATH = _MODEL_DIR / "knn.pkl"
_SCALER_PATH = _MODEL_DIR / "scaler.pkl"

# Production joblib pipeline paths
_PIPELINE_LR_PATH = _MODEL_DIR / "pipeline_lr.joblib"
_PIPELINE_DT_PATH = _MODEL_DIR / "pipeline_dt.joblib"
_PIPELINE_KNN_PATH = _MODEL_DIR / "pipeline_knn.joblib"
_METRICS_PATH = _MODEL_DIR / "eval_metrics.json"
_FEEDBACK_COUNT_PATH = _MODEL_DIR / "feedback_count.json"


def _generate_training_data(n_samples: int = 800) -> pd.DataFrame:
    """Generate realistic synthetic startup viability dataset."""
    np.random.seed(42)

    keyword_relevance = np.random.beta(3, 2, n_samples)
    sentiment_polarity = np.random.normal(0.15, 0.35, n_samples).clip(-1, 1)
    market_saturation = np.random.beta(2, 3, n_samples)
    trend_score = np.random.beta(2.5, 2, n_samples)
    target_clarity = np.random.beta(3, 2, n_samples)
    usp_score = np.random.beta(2, 2, n_samples)

    composite = (
        0.25 * keyword_relevance
        + 0.15 * (sentiment_polarity + 1) / 2
        + 0.20 * (1 - market_saturation)
        + 0.20 * trend_score
        + 0.10 * target_clarity
        + 0.10 * usp_score
    )
    noise = np.random.normal(0, 0.05, n_samples)
    composite = (composite + noise).clip(0, 1)
    viable = (composite > 0.50).astype(int)

    return pd.DataFrame({
        "keyword_relevance": keyword_relevance,
        "sentiment_polarity": sentiment_polarity,
        "market_saturation": market_saturation,
        "trend_score": trend_score,
        "target_clarity": target_clarity,
        "usp_score": usp_score,
        "viable": viable,
    })


FEATURE_COLUMNS = [
    "keyword_relevance",
    "sentiment_polarity",
    "market_saturation",
    "trend_score",
    "target_clarity",
    "usp_score",
]


def _load_pipelines():
    """Load joblib pipelines or migrate from legacy pickles."""
    paths = [_PIPELINE_LR_PATH, _PIPELINE_DT_PATH, _PIPELINE_KNN_PATH]
    if all(p.exists() for p in paths):
        try:
            lr = joblib.load(_PIPELINE_LR_PATH)
            dt = joblib.load(_PIPELINE_DT_PATH)
            knn = joblib.load(_PIPELINE_KNN_PATH)
            metrics = json.loads(_METRICS_PATH.read_text()) if _METRICS_PATH.exists() else {}
            logger.info("Loaded joblib pipelines from disk.")
            return lr, dt, knn, metrics
        except Exception as exc:
            logger.warning("Failed to load pipelines: %s", exc)

    from app.ml.trainer import train_models
    return train_models(use_grid_search=True)


def _load_legacy():
    """Load legacy separate model + scaler pickles."""
    import pickle
    with open(_LR_PATH, "rb") as f:
        lr = pickle.load(f)
    with open(_DT_PATH, "rb") as f:
        dt = pickle.load(f)
    with open(_KNN_PATH, "rb") as f:
        knn = pickle.load(f)
    with open(_SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    metrics = json.loads(_METRICS_PATH.read_text()) if _METRICS_PATH.exists() else {}
    return lr, dt, knn, scaler, metrics


class ModelStore:
    """Singleton holding trained pipelines and feedback state."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def initialize(self):
        if self._initialized:
            return
        self.use_pipelines = False
        try:
            self.lr, self.dt, self.knn, self.eval_metrics = _load_pipelines()
            self.use_pipelines = True
            self.scaler = None
        except Exception:
            self.lr, self.dt, self.knn, self.scaler, self.eval_metrics = _load_legacy()
            self.use_pipelines = False
        self._feedback_since_train = self._read_feedback_count()
        self._initialized = True

    def _read_feedback_count(self) -> int:
        if _FEEDBACK_COUNT_PATH.exists():
            try:
                return json.loads(_FEEDBACK_COUNT_PATH.read_text()).get("count", 0)
            except Exception:
                pass
        return 0

    def _write_feedback_count(self, count: int) -> None:
        _FEEDBACK_COUNT_PATH.write_text(json.dumps({"count": count}))

    def record_feedback(self) -> bool:
        """Increment feedback counter; retrain when threshold reached."""
        from app.core.config import settings
        from app.services.database import get_feedback_for_training

        self._feedback_since_train += 1
        self._write_feedback_count(self._feedback_since_train)

        if self._feedback_since_train < settings.MODEL_RETRAIN_THRESHOLD:
            return False

        logger.info("Feedback threshold reached — retraining models...")
        rows = get_feedback_for_training()
        from app.ml.trainer import train_models
        self.lr, self.dt, self.knn, self.eval_metrics = train_models(
            feedback_rows=rows,
            use_grid_search=False,
        )
        self.use_pipelines = True
        self._feedback_since_train = 0
        self._write_feedback_count(0)
        return True

    @property
    def is_ready(self) -> bool:
        return self._initialized

    @property
    def feedback_count(self) -> int:
        return self._feedback_since_train if self._initialized else 0


model_store = ModelStore()


def build_feature_vector(
    keyword_relevance: float,
    sentiment_polarity: float,
    market_saturation: float,
    trend_score: float,
    target_clarity: float = 0.6,
    usp_score: float = 0.5,
) -> np.ndarray:
    return np.array([[
        np.clip(keyword_relevance, 0, 1),
        np.clip(sentiment_polarity, -1, 1),
        np.clip(market_saturation / 100.0, 0, 1),
        np.clip(trend_score / 100.0, 0, 1),
        np.clip(target_clarity, 0, 1),
        np.clip(usp_score, 0, 1),
    ]])


def _predict_one(
    pipeline_or_model,
    feature_vector: np.ndarray,
    *,
    use_pipeline: bool,
    scaler=None,
) -> tuple:
    if use_pipeline:
        X = feature_vector
        prob = pipeline_or_model.predict_proba(X)[0]
    else:
        X_scaled = scaler.transform(feature_vector)
        prob = pipeline_or_model.predict_proba(X_scaled)[0]
    return prob


def run_predictions(feature_vector: np.ndarray) -> List[MLPrediction]:
    store = model_store
    if not store.is_ready:
        store.initialize()

    predictions: List[MLPrediction] = []
    models = [
        ("Logistic Regression", store.lr),
        ("Decision Tree", store.dt),
        ("KNN", store.knn),
    ]

    for name, model in models:
        prob = _predict_one(
            model,
            feature_vector,
            use_pipeline=store.use_pipelines,
            scaler=store.scaler,
        )
        viability = round(float(prob[1]) * 100, 2)
        entry = MLPrediction(
            model_name=name,
            viability_score=viability,
            label="Viable" if viability >= 50 else "Not Viable",
            confidence=round(float(max(prob)), 4),
        )
        if name == "Logistic Regression" and hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf", model)
            if hasattr(clf, "coef_"):
                entry.feature_importances = {
                    col: round(float(abs(coef)), 4)
                    for col, coef in zip(FEATURE_COLUMNS, clf.coef_[0])
                }
        elif name == "Decision Tree" and hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf", model)
            if hasattr(clf, "feature_importances_"):
                entry.feature_importances = {
                    col: round(float(imp), 4)
                    for col, imp in zip(FEATURE_COLUMNS, clf.feature_importances_)
                }
        elif name == "Decision Tree" and hasattr(model, "feature_importances_"):
            entry.feature_importances = {
                col: round(float(imp), 4)
                for col, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
            }
        predictions.append(entry)

    return predictions


def ensemble_score(predictions: List[MLPrediction]) -> float:
    weights = {"Logistic Regression": 0.40, "Decision Tree": 0.35, "KNN": 0.25}
    total = sum(weights.get(p.model_name, 0.33) * p.viability_score for p in predictions)
    return round(total, 2)


def get_viability_label(score: float) -> str:
    if score >= 65:
        return "Viable"
    elif score >= 40:
        return "Borderline"
    return "Not Viable"


def get_eval_metrics() -> Dict:
    store = model_store
    if not store.is_ready:
        store.initialize()
    return store.eval_metrics
