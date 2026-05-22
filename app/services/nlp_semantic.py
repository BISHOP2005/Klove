"""
Semantic NLP — Sentence-BERT embeddings, RAKE keywords, LDA topic modeling.
Lazy-loads heavy models on first use.
"""

import logging
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity

from app.core.config import settings
from app.core.cache import cache, nlp_cache_key
from app.models.schemas import KeywordScore

logger = logging.getLogger(__name__)

_embedder = None
_embedder_failed = False


def _get_embedder():
    global _embedder, _embedder_failed
    if _embedder_failed or not settings.USE_SENTENCE_TRANSFORMERS:
        return None
    if _embedder is not None:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading SentenceTransformer: %s", settings.SBERT_MODEL)
        _embedder = SentenceTransformer(settings.SBERT_MODEL)
        return _embedder
    except Exception as exc:
        logger.warning("SentenceTransformer unavailable: %s", exc)
        _embedder_failed = True
        return None


def embed_text(text: str) -> Optional[np.ndarray]:
    model = _get_embedder()
    if model is None:
        return None
    return model.encode(text, normalize_embeddings=True)


def cosine_similarity_score(text_a: str, text_b: str) -> float:
    """
    Cosine similarity between two texts (0–100 scale).
    Falls back to token overlap if embeddings unavailable.
    """
    emb_a = embed_text(text_a)
    emb_b = embed_text(text_b)
    if emb_a is not None and emb_b is not None:
        sim = float(cosine_similarity([emb_a], [emb_b])[0][0])
        return round(max(0.0, min(100.0, sim * 100)), 2)

    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a:
        return 0.0
    overlap = len(words_a & words_b) / len(words_a)
    return round(min(100.0, overlap * 100), 2)


def extract_rake_keywords(text: str, top_n: int = 10) -> List[KeywordScore]:
    """Extract keywords using RAKE algorithm."""
    try:
        from rake_nltk import Rake
        r = Rake(min_length=2, max_length=4)
        r.extract_keywords_from_text(text)
        ranked = r.get_ranked_phrases_with_scores()[:top_n]
        return [
            KeywordScore(keyword=phrase, score=round(min(1.0, score / 10.0), 4), frequency=1)
            for score, phrase in ranked
            if phrase
        ]
    except Exception as exc:
        logger.debug("RAKE extraction failed: %s", exc)
        return []


def extract_lda_topics(
    texts: List[str],
    n_topics: Optional[int] = None,
    top_words: int = 5,
) -> List[str]:
    """
    LDA topic modeling over a corpus (idea + reference docs).
    Returns human-readable topic labels.
    """
    if not texts or len(texts) < 2:
        return []

    n_topics = n_topics or min(settings.LDA_N_TOPICS, len(texts) - 1)
    n_topics = max(1, min(n_topics, 5))

    try:
        vectorizer = CountVectorizer(
            max_features=200,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        dtm = vectorizer.fit_transform(texts)
        if dtm.shape[1] < 2:
            return []

        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=15,
            learning_method="online",
        )
        lda.fit(dtm)
        feature_names = vectorizer.get_feature_names_out()

        topics: List[str] = []
        for topic_idx, topic in enumerate(lda.components_):
            top_indices = topic.argsort()[-top_words:][::-1]
            words = [feature_names[i] for i in top_indices if topic[i] > 0]
            if words:
                topics.append(f"Topic {topic_idx + 1}: {', '.join(words)}")
        return topics
    except Exception as exc:
        logger.warning("LDA topic extraction failed: %s", exc)
        return []


async def get_semantic_analysis(text: str) -> dict:
    """
    Cached bundle: embedding dim, RAKE keywords, LDA topics for one idea.
    """
    key = nlp_cache_key(text)
    cached = await cache.get(key)
    if cached is not None:
        return cached

    reference = [
        "machine learning artificial intelligence startup funding",
        "mobile app social platform user engagement growth",
        "fintech payments digital banking investment",
        "healthcare telemedicine wellness fitness tracking",
        "saas enterprise cloud automation workflow",
    ]
    rake_kw = extract_rake_keywords(text, top_n=10)
    topics = extract_lda_topics([text] + reference, n_topics=settings.LDA_N_TOPICS)
    embedding = embed_text(text)
    result = {
        "rake_keywords": [k.model_dump() for k in rake_kw],
        "topics": topics,
        "embedding_available": embedding is not None,
        "embedding_dim": int(embedding.shape[0]) if embedding is not None else 0,
    }
    await cache.set(key, result, ttl=settings.CACHE_NLP_TTL)
    return result
