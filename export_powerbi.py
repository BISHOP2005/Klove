"""
export_powerbi.py — Export SQLite analysis data to CSV for Power BI.

Run this script after collecting some analyses to generate Power BI-ready CSVs:
    python export_powerbi.py

Generates:
    powerbi_exports/
        analyses_summary.csv     — One row per analysis
        market_signals.csv       — All scraped signals
        model_metrics.csv        — ML evaluation metrics
        category_breakdown.csv   — Category-wise viability stats
"""

import json
import logging
import csv
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("powerbi_exports")
OUTPUT_DIR.mkdir(exist_ok=True)


def export_analyses():
    """Export all analysis records to CSV."""
    from app.services.database import _SessionLocal, AnalysisRecord, MarketSignalRecord
    from app.ml.predictor import get_eval_metrics

    db = _SessionLocal()

    try:
        # ── Analyses Summary ──────────────────────────────────────────────
        records = db.query(AnalysisRecord).order_by(AnalysisRecord.created_at.desc()).all()
        analyses_path = OUTPUT_DIR / "analyses_summary.csv"

        with open(analyses_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id", "idea", "category", "target_market",
                "viability_score", "viability_label",
                "sentiment_label", "sentiment_polarity",
                "market_saturation", "trend_score",
                "signals_count", "processing_time_seconds", "created_at"
            ])
            for r in records:
                writer.writerow([
                    r.id, r.idea[:200], r.category, r.target_market or "",
                    r.viability_score, r.viability_label,
                    r.sentiment_label, r.sentiment_polarity,
                    r.market_saturation, r.trend_score,
                    r.signals_count, r.processing_time,
                    r.created_at.isoformat() if r.created_at else ""
                ])
        logger.info("Exported %d analyses → %s", len(records), analyses_path)

        # ── Market Signals ────────────────────────────────────────────────
        signals = db.query(MarketSignalRecord).all()
        signals_path = OUTPUT_DIR / "market_signals.csv"

        with open(signals_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "analysis_id", "source", "title", "snippet", "sentiment", "url", "created_at"])
            for s in signals:
                writer.writerow([
                    s.id, s.analysis_id, s.source,
                    s.title[:200], s.snippet[:400], s.sentiment,
                    s.url or "", s.created_at.isoformat() if s.created_at else ""
                ])
        logger.info("Exported %d market signals → %s", len(signals), signals_path)

        # ── ML Model Metrics ──────────────────────────────────────────────
        metrics = get_eval_metrics()
        metrics_path = OUTPUT_DIR / "model_metrics.csv"

        with open(metrics_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "accuracy", "precision", "recall", "f1", "cv_mean", "cv_std"])
            for model_name, m in metrics.items():
                writer.writerow([
                    model_name, m["accuracy"], m["precision"],
                    m["recall"], m["f1"], m["cv_mean"], m["cv_std"]
                ])
        logger.info("Exported model metrics → %s", metrics_path)

        # ── Category Breakdown ────────────────────────────────────────────
        from sqlalchemy import func
        category_stats = (
            db.query(
                AnalysisRecord.category,
                func.count(AnalysisRecord.id).label("count"),
                func.avg(AnalysisRecord.viability_score).label("avg_viability"),
                func.avg(AnalysisRecord.market_saturation).label("avg_saturation"),
                func.avg(AnalysisRecord.trend_score).label("avg_trend"),
            )
            .group_by(AnalysisRecord.category)
            .all()
        )

        cat_path = OUTPUT_DIR / "category_breakdown.csv"
        with open(cat_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["category", "count", "avg_viability_score", "avg_market_saturation", "avg_trend_score"])
            for row in category_stats:
                writer.writerow([
                    row.category, row.count,
                    round(float(row.avg_viability or 0), 2),
                    round(float(row.avg_saturation or 0), 2),
                    round(float(row.avg_trend or 0), 2),
                ])
        logger.info("Exported category breakdown → %s", cat_path)

    finally:
        db.close()


if __name__ == "__main__":
    print("=" * 60)
    print("  Power BI Export — AI Startup Validator")
    print("=" * 60)

    from app.ml.predictor import model_store
    model_store.initialize()

    export_analyses()

    print(f"\n✅ All CSV exports saved to: {OUTPUT_DIR.resolve()}")
    print("\nImport into Power BI:")
    print("  1. Open Power BI Desktop")
    print("  2. Home → Get Data → Text/CSV")
    print("  3. Select each CSV from the powerbi_exports/ folder")
    print("  4. Build relationships on 'analysis_id' / 'id' columns")
    print("\nSuggested Power BI Visuals:")
    print("  • Gauge chart: Average viability score")
    print("  • Donut chart: Viable vs Not-Viable count")
    print("  • Bar chart: Viability by category")
    print("  • Line chart: Viability scores over time")
    print("  • Stacked bar: Sentiment breakdown by category")
    print("  • Table: Top ideas with scores and labels")
    print("  • Matrix: Model accuracy comparison (Precision / Recall / F1)")
