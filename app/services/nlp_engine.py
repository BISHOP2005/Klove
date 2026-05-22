"""
NLP Engine — Text preprocessing, TF-IDF vectorization, keyword extraction,
and sentiment analysis using NLTK + TextBlob.
"""

import re
import math
import logging
from typing import List, Tuple, Dict
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer

from app.models.schemas import KeywordScore, SentimentDetail

logger = logging.getLogger(__name__)

# ─── NLTK Downloads (idempotent) ─────────────────────────────────────────────

def _ensure_nltk_data() -> None:
    """Download required NLTK datasets if not present."""
    resources = [
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except (LookupError, OSError):
            logger.info("Downloading NLTK package: %s", pkg)
            nltk.download(pkg, quiet=True)


_ensure_nltk_data()

# ─── Singletons ───────────────────────────────────────────────────────────────

_lemmatizer = WordNetLemmatizer()
_stemmer = PorterStemmer()
_stop_words = set(stopwords.words("english"))

# Domain-specific stopwords to remove from startup keyword analysis
_DOMAIN_STOPWORDS = {
    "startup", "idea", "business", "company", "platform", "app",
    "solution", "service", "product", "system", "use", "using",
    "based", "powered", "driven", "enabled"
}
_COMBINED_STOPS = _stop_words | _DOMAIN_STOPWORDS


# ─── Text Preprocessing ───────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove URLs, special characters, and excessive whitespace."""
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"[^a-zA-Z0-9\s\-]", " ", text)       # keep hyphens
    text = re.sub(r"\s+", " ", text)                      # collapse spaces
    return text.strip().lower()


def tokenize_and_lemmatize(text: str) -> List[str]:
    """Tokenize → remove stops → lemmatize."""
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    lemmatized = [
        _lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok.isalpha() and tok not in _COMBINED_STOPS and len(tok) > 2
    ]
    return lemmatized


def preprocess_for_tfidf(text: str) -> str:
    """Return a clean, lemmatized string suitable for TF-IDF."""
    return " ".join(tokenize_and_lemmatize(text))


# ─── Keyword Extraction ───────────────────────────────────────────────────────

def extract_keywords(text: str, top_n: int = 10) -> List[KeywordScore]:
    """
    Extract top-N keywords using TF-IDF on the input text plus a small
    reference corpus of startup-related sentences to give IDF context.
    """
    reference_corpus = [
        "machine learning artificial intelligence deep neural network",
        "mobile application social media platform users engagement",
        "ecommerce online shopping delivery logistics supply chain",
        "fintech payments banking digital wallet investment portfolio",
        "healthcare medical patient doctor telemedicine diagnostics",
        "education students learning online courses certification skills",
        "sustainability environment green energy renewable climate",
        "saas software subscription enterprise cloud computing api",
        "fitness health workout nutrition wellness wearable tracking",
        "marketplace peer service gig economy freelance remote",
    ]

    processed_query = preprocess_for_tfidf(text)
    corpus = reference_corpus + [processed_query]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=200)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()

    # Scores for the last document (user's idea)
    query_vector = tfidf_matrix[-1].toarray()[0]
    scored = [(feature_names[i], query_vector[i]) for i in range(len(feature_names)) if query_vector[i] > 0]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Count raw frequencies in original text
    raw_tokens = tokenize_and_lemmatize(text)
    freq_counter = Counter(raw_tokens)

    results: List[KeywordScore] = []
    for kw, score in scored[:top_n]:
        # frequency count for single-word keywords
        freq = freq_counter.get(kw, 1)
        results.append(KeywordScore(keyword=kw, score=round(score, 4), frequency=freq))

    return results


def get_tfidf_features(text: str, top_n: int = 15) -> List[str]:
    """Return top TF-IDF feature strings (used for report display)."""
    keywords = extract_keywords(text, top_n=top_n)
    return [kw.keyword for kw in keywords]


# ─── Sentiment Analysis ───────────────────────────────────────────────────────

def analyze_sentiment(text: str) -> SentimentDetail:
    """
    Compute sentiment polarity and subjectivity using TextBlob.
    Returns a SentimentDetail model.
    """
    blob = TextBlob(text)
    polarity: float = blob.sentiment.polarity        # -1 to +1
    subjectivity: float = blob.sentiment.subjectivity  # 0 to 1

    # Map polarity to label
    if polarity > 0.15:
        label = "Positive"
    elif polarity < -0.15:
        label = "Negative"
    else:
        label = "Neutral"

    # Heuristic confidence based on distance from neutral and subjectivity
    confidence = min(1.0, abs(polarity) * 1.5 + 0.3)

    return SentimentDetail(
        label=label,
        polarity=round(polarity, 4),
        subjectivity=round(subjectivity, 4),
        confidence=round(confidence, 4),
    )


# ─── Trend Scoring ────────────────────────────────────────────────────────────

# Keywords associated with trending tech domains in 2024-25
_TRENDING_KEYWORDS: Dict[str, float] = {
    "ai": 1.0, "artificial intelligence": 1.0, "machine learning": 0.95,
    "generative": 0.9, "llm": 0.9, "gpt": 0.85, "automation": 0.8,
    "sustainability": 0.85, "green": 0.75, "climate": 0.8,
    "health": 0.75, "mental health": 0.85, "wellness": 0.75,
    "remote": 0.7, "gig economy": 0.7, "freelance": 0.65,
    "fintech": 0.8, "crypto": 0.6, "blockchain": 0.65, "defi": 0.6,
    "edtech": 0.75, "personalized": 0.8, "recommendation": 0.7,
    "computer vision": 0.85, "nlp": 0.85, "voice": 0.7,
    "iot": 0.7, "wearable": 0.75, "augmented reality": 0.7,
    "marketplace": 0.65, "b2b": 0.7, "saas": 0.8, "api": 0.7,
    "no-code": 0.75, "low-code": 0.7, "cybersecurity": 0.8,
    "logistics": 0.65, "supply chain": 0.7, "delivery": 0.65,
}


def compute_trend_score(text: str) -> float:
    """
    Score 0–100 representing how well the idea aligns with current tech trends.
    Checks for trending keywords with weighted scoring.
    """
    lower_text = text.lower()
    matched_score = 0.0
    max_possible = 0.0

    for kw, weight in _TRENDING_KEYWORDS.items():
        max_possible += weight
        if kw in lower_text:
            matched_score += weight

    if max_possible == 0:
        return 50.0  # fallback

    # Normalize to 0–100 with a logarithmic amplifier
    raw_ratio = matched_score / max_possible
    amplified = math.log1p(raw_ratio * 9) / math.log1p(9)  # log scale
    return round(min(100.0, amplified * 100), 2)


# ─── Category Detection ───────────────────────────────────────────────────────

_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Health & Fitness": ["health", "fitness", "workout", "medical", "wellness", "doctor", "diet", "nutrition", "gym", "mental"],
    "EdTech": ["education", "learning", "student", "course", "tutoring", "skill", "training", "certification", "school", "teach"],
    "FinTech": ["finance", "payment", "banking", "investment", "wallet", "crypto", "loan", "insurance", "money", "fintech"],
    "E-Commerce": ["shopping", "ecommerce", "marketplace", "sell", "buy", "delivery", "retail", "store", "product", "commerce"],
    "SaaS": ["saas", "software", "subscription", "enterprise", "b2b", "dashboard", "analytics", "workflow", "automation", "crm"],
    "AI/ML": ["ai", "artificial intelligence", "machine learning", "nlp", "neural", "model", "prediction", "recommendation", "deep learning"],
    "Sustainability": ["sustainability", "green", "climate", "environment", "renewable", "carbon", "eco", "energy", "recycling"],
    "Social": ["social", "community", "connect", "network", "dating", "friend", "share", "media", "chat", "messaging"],
    "Logistics": ["logistics", "delivery", "supply chain", "shipping", "warehouse", "freight", "transport", "tracking", "fleet"],
}


def detect_category(text: str) -> str:
    """Heuristically detect the most likely startup category."""
    lower = text.lower()
    scores: Dict[str, int] = {}
    for category, keywords in _CATEGORY_KEYWORDS.items():
        count = sum(1 for kw in keywords if kw in lower)
        if count:
            scores[category] = count
    if not scores:
        return "Other"
    return max(scores, key=scores.get)
