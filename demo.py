"""
demo.py — End-to-end demo script to validate the full pipeline locally.

Run this to verify everything works before starting the server:
    python demo.py
"""

import asyncio
import json
import logging
logging.basicConfig(level=logging.WARNING)  # suppress verbose output in demo

from app.models.schemas import IdeaRequest, CategoryEnum
from app.services.analyzer import analyze_idea, get_sentiment_score


DEMO_IDEAS = [
    {
        "idea": "AI-based fitness coach for home workouts with personalized plans",
        "category": CategoryEnum.HEALTH_FITNESS,
        "target_market": "Young professionals aged 25-35",
    },
    {
        "idea": "Blockchain-based platform to verify academic credentials for universities",
        "category": CategoryEnum.EDTECH,
        "target_market": "Universities and employers globally",
    },
    {
        "idea": "Hyper-local food delivery service for home-cooked meals by local chefs",
        "category": None,
        "target_market": None,
    },
]


async def run_demo():
    print("\n" + "=" * 70)
    print("  🚀 AI Startup Idea Validator — End-to-End Demo")
    print("=" * 70)

    from app.ml.predictor import model_store
    print("\n[*] Loading ML models...")
    model_store.initialize()
    print(f"    ✓ Models ready: {model_store.is_ready}")

    for i, idea_data in enumerate(DEMO_IDEAS, 1):
        print(f"\n{'─' * 70}")
        print(f"  Idea #{i}: {idea_data['idea'][:60]}...")
        print(f"{'─' * 70}")

        request = IdeaRequest(**idea_data)
        result = await analyze_idea(request)

        print(f"  Category          : {result.category}")
        print(f"  Viability Score   : {result.viability_score:.1f}% — {result.viability_label}")
        print(f"  Sentiment         : {result.sentiment.label} (polarity: {result.sentiment.polarity:.2f})")
        print(f"  Market Saturation : {result.market_saturation:.1f}% — {result.market_saturation_label}")
        print(f"  Trend Score       : {result.trend_score:.1f}%")
        print(f"\n  Top Keywords:")
        for kw in result.top_keywords[:5]:
            print(f"    • {kw.keyword:<20} score={kw.score:.4f}")

        print(f"\n  ML Predictions:")
        for pred in result.predictions:
            print(f"    • {pred.model_name:<22} → {pred.viability_score:.1f}% ({pred.label}) [conf: {pred.confidence:.2f}]")

        print(f"\n  Market Signals Found: {len(result.market_signals)}")
        for sig in result.market_signals[:2]:
            print(f"    [{sig.source}] {sig.title[:60]}...")
            print(f"     Sentiment: {sig.sentiment}")

        print(f"\n  Insights ({len(result.insights)}):")
        for ins in result.insights[:3]:
            print(f"    [{ins.type.upper()}] {ins.message[:80]}...")

        print(f"\n  Suggestions:")
        for s in result.suggestions[:3]:
            print(f"    ✓ {s[:80]}...")

        print(f"\n  ⏱  Processing time: {result.processing_time_seconds:.2f}s")

    print(f"\n{'=' * 70}")
    print("  ✅ Demo Complete — All pipeline stages working correctly!")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    asyncio.run(run_demo())
