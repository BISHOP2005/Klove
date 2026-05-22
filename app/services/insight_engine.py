"""
Insight & Suggestion Generator.

Takes analysis signals and generates human-readable, actionable insights
and recommendations. This makes the platform "explainable" beyond just scores.
"""

from typing import List, Tuple
from app.models.schemas import InsightItem, SentimentDetail


def generate_insights(
    viability_score: float,
    sentiment: SentimentDetail,
    market_saturation: float,
    trend_score: float,
    category: str,
    top_keywords: List[str],
) -> Tuple[List[InsightItem], List[str]]:
    """
    Generate contextual insights and actionable suggestions based on analysis.

    Returns:
        insights: List of InsightItem (type + message)
        suggestions: List of plain-string actionable recommendations
    """
    insights: List[InsightItem] = []
    suggestions: List[str] = []

    # ── Viability Insights ──────────────────────────────────────────────────
    if viability_score >= 70:
        insights.append(InsightItem(
            type="opportunity",
            message=f"Strong viability score ({viability_score:.0f}/100) — the ML ensemble sees high potential in this idea."
        ))
    elif viability_score >= 50:
        insights.append(InsightItem(
            type="warning",
            message=f"Moderate viability ({viability_score:.0f}/100) — promising but requires differentiation to stand out."
        ))
    else:
        insights.append(InsightItem(
            type="warning",
            message=f"Low viability score ({viability_score:.0f}/100) — significant risks detected. Consider pivoting or narrowing the scope."
        ))

    # ── Sentiment Insights ──────────────────────────────────────────────────
    if sentiment.label == "Positive":
        insights.append(InsightItem(
            type="opportunity",
            message=f"Positive market sentiment (polarity: {sentiment.polarity:.2f}) — the concept resonates well with online communities."
        ))
    elif sentiment.label == "Negative":
        insights.append(InsightItem(
            type="warning",
            message=f"Negative sentiment detected (polarity: {sentiment.polarity:.2f}) — the market may be skeptical. Address pain points explicitly."
        ))
    else:
        insights.append(InsightItem(
            type="suggestion",
            message="Neutral sentiment detected — strengthen your value proposition narrative to generate stronger positive signals."
        ))

    # ── Market Saturation Insights ──────────────────────────────────────────
    if market_saturation >= 70:
        insights.append(InsightItem(
            type="warning",
            message=f"High market saturation ({market_saturation:.0f}%) — this space is crowded. You'll need a strong differentiator (niche, UX, price)."
        ))
        suggestions.append("Focus on a highly specific niche or underserved demographic to avoid direct competition with incumbents.")
        suggestions.append("Consider a Blue Ocean Strategy — identify uncontested market segments.")
    elif market_saturation >= 40:
        insights.append(InsightItem(
            type="suggestion",
            message=f"Moderate market saturation ({market_saturation:.0f}%) — opportunity exists with the right positioning."
        ))
        suggestions.append("Benchmark top 3 competitors and identify feature gaps your product can fill.")
    else:
        insights.append(InsightItem(
            type="opportunity",
            message=f"Low market saturation ({market_saturation:.0f}%) — early mover advantage available! Move quickly to capture market share."
        ))
        suggestions.append("File provisional patents or establish brand presence early to capture first-mover advantage.")

    # ── Trend Insights ──────────────────────────────────────────────────────
    if trend_score >= 70:
        insights.append(InsightItem(
            type="opportunity",
            message=f"High trend alignment ({trend_score:.0f}%) — your idea is riding a strong macro trend, which improves investor appeal."
        ))
    elif trend_score >= 40:
        insights.append(InsightItem(
            type="suggestion",
            message=f"Moderate trend alignment ({trend_score:.0f}%) — consider adding trend-aligned keywords and features (AI, sustainability, etc.)."
        ))
        suggestions.append("Integrate trending technology (e.g., AI, Gen-AI features) to increase investor and user interest.")
    else:
        insights.append(InsightItem(
            type="warning",
            message=f"Low trend alignment ({trend_score:.0f}%) — the idea may feel dated. Validate demand before investing heavily."
        ))
        suggestions.append("Run a lean experiment (landing page + waitlist) to validate demand before committing resources.")

    # ── Category-Specific Insights ──────────────────────────────────────────
    category_tips = {
        "Health & Fitness": [
            "Consider HIPAA compliance early if dealing with health data.",
            "Partnerships with gyms or insurance providers can accelerate B2B traction.",
        ],
        "EdTech": [
            "School/university partnerships can provide instant distribution.",
            "Gamification dramatically improves retention in EdTech — prioritize it.",
        ],
        "FinTech": [
            "Regulatory compliance (PCI-DSS, KYC/AML) is non-negotiable — budget for legal.",
            "Trust signals (security badges, audit reports) are critical for user adoption.",
        ],
        "E-Commerce": [
            "Unit economics (CAC vs LTV) must be validated before scaling ads.",
            "Logistics partnerships can reduce fulfillment costs by 20–40%.",
        ],
        "SaaS": [
            "Focus on a tight ICP (Ideal Customer Profile) and nail one use-case before expanding.",
            "Annual contracts improve cash flow and reduce churn — offer incentives early.",
        ],
        "AI/ML": [
            "Data moat is your competitive advantage — build proprietary datasets early.",
            "Explain the AI outputs to users — 'black box' products lose enterprise trust.",
        ],
        "Sustainability": [
            "ESG reporting requirements are expanding — position as a compliance solution.",
            "Impact metrics (carbon saved, waste reduced) are powerful marketing tools.",
        ],
        "Social": [
            "Network effects are critical — design viral loops (invite friends, share rewards) from day one.",
            "Monetization should be deferred until you have genuine engagement metrics.",
        ],
        "Logistics": [
            "Real-time tracking is table stakes — differentiate on transparency and ETA accuracy.",
            "Driver/fleet relationships are your actual moat, not the app.",
        ],
    }

    tips = category_tips.get(category, [
        "Validate your riskiest assumption first with the smallest possible experiment.",
        "Talk to at least 20 potential customers before writing a line of code.",
    ])

    for tip in tips:
        insights.append(InsightItem(type="suggestion", message=tip))
        suggestions.append(tip)

    # ── Keyword-based suggestions ───────────────────────────────────────────
    if any(kw in ["ai", "machine learning", "generative", "llm"] for kw in top_keywords):
        suggestions.append("Highlight AI capabilities prominently — 'AI-powered' is a strong investor signal in 2024–25.")

    if any(kw in ["personalized", "recommendation", "adaptive"] for kw in top_keywords):
        suggestions.append("Personalization is a key differentiator — invest in a recommendation engine early.")

    # ── Funding suggestion ──────────────────────────────────────────────────
    if viability_score >= 60 and trend_score >= 50:
        suggestions.append("Consider applying to accelerator programs (Y Combinator, Techstars) — this idea profile aligns well with their intake criteria.")

    # Deduplicate suggestions
    seen = set()
    unique_suggestions = []
    for s in suggestions:
        if s not in seen:
            seen.add(s)
            unique_suggestions.append(s)

    return insights, unique_suggestions[:6]  # max 6 suggestions
