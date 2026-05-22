"""Semantic NLP tests (no heavy model download)."""

import os
os.environ["USE_SENTENCE_TRANSFORMERS"] = "false"

from app.services.nlp_semantic import extract_rake_keywords, extract_lda_topics, cosine_similarity_score


def test_rake_keywords():
    kws = extract_rake_keywords("machine learning startup for personalized fitness coaching", top_n=5)
    assert isinstance(kws, list)


def test_lda_topics():
    topics = extract_lda_topics([
        "ai machine learning startup funding",
        "fitness health workout tracking wearable",
    ], n_topics=2)
    assert isinstance(topics, list)


def test_cosine_fallback_overlap():
    score = cosine_similarity_score("ai fitness coach", "ai fitness coaching platform")
    assert 0 <= score <= 100
