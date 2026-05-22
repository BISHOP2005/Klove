"""
ML training, hyperparameter tuning, and feedback-driven retraining.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from app.core.config import settings
from app.ml.predictor import (
    FEATURE_COLUMNS,
    _generate_training_data,
    _MODEL_DIR,
    _LR_PATH,
    _DT_PATH,
    _KNN_PATH,
    _PIPELINE_LR_PATH,
    _PIPELINE_DT_PATH,
    _PIPELINE_KNN_PATH,
    _METRICS_PATH,
)

logger = logging.getLogger(__name__)


def _evaluate_model(name: str, pipeline: Pipeline, X_test, y_test, X_train, y_train, cv) -> dict:
    preds = pipeline.predict(X_test)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
    return {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "f1": round(f1_score(y_test, preds, zero_division=0), 4),
        "cv_mean": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }


def train_models(
    n_samples: int = 800,
    use_grid_search: bool = True,
    feedback_rows: Optional[List[dict]] = None,
) -> Tuple[Pipeline, Pipeline, Pipeline, Dict]:
    """
    Train sklearn Pipelines with optional GridSearchCV.
    Merges synthetic data with user feedback when provided.
    """
    logger.info("Training ML pipelines (grid_search=%s)...", use_grid_search)

    df = _generate_training_data(n_samples=n_samples)

    if feedback_rows:
        fb_df = pd.DataFrame(feedback_rows)
        if not fb_df.empty and "viable" in fb_df.columns:
            for col in FEATURE_COLUMNS:
                if col not in fb_df.columns:
                    fb_df[col] = 0.5
            df = pd.concat([df, fb_df[FEATURE_COLUMNS + ["viable"]]], ignore_index=True)
            logger.info("Merged %d feedback rows into training set", len(fb_df))

    X = df[FEATURE_COLUMNS].values
    y = df["viable"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(
        n_splits=settings.GRID_SEARCH_CV_FOLDS,
        shuffle=True,
        random_state=42,
    )

    pipelines: Dict[str, Pipeline] = {}
    metrics: Dict[str, dict] = {}

    configs = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), {
            "clf__C": [0.1, 1.0, 10.0],
        }),
        ("Decision Tree", DecisionTreeClassifier(random_state=42), {
            "clf__max_depth": [4, 6, 8],
            "clf__min_samples_leaf": [5, 10, 15],
        }),
        ("KNN", KNeighborsClassifier(metric="euclidean"), {
            "clf__n_neighbors": [5, 7, 11],
            "clf__weights": ["uniform", "distance"],
        }),
    ]

    paths = {
        "Logistic Regression": _PIPELINE_LR_PATH,
        "Decision Tree": _PIPELINE_DT_PATH,
        "KNN": _PIPELINE_KNN_PATH,
    }

    for name, clf, param_grid in configs:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])

        if use_grid_search:
            search = GridSearchCV(
                pipe,
                param_grid,
                cv=cv,
                scoring="accuracy",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best = search.best_estimator_
            logger.info("%s best params: %s", name, search.best_params_)
        else:
            best = pipe
            best.fit(X_train, y_train)

        pipelines[name] = best
        metrics[name] = _evaluate_model(name, best, X_test, y_test, X_train, y_train, cv)
        joblib.dump(best, paths[name])
        logger.info(
            "%s → Acc: %.2f | CV: %.2f±%.2f",
            name,
            metrics[name]["accuracy"],
            metrics[name]["cv_mean"],
            metrics[name]["cv_std"],
        )

    _METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    logger.info("Pipelines persisted to %s", _MODEL_DIR)

    return (
        pipelines["Logistic Regression"],
        pipelines["Decision Tree"],
        pipelines["KNN"],
        metrics,
    )
