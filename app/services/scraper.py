"""
Web Intelligence / Scraping Service.

Fetches market signals from:
  - Product Hunt (web scrape)
  - Reddit (JSON API — no auth required for public listings)
  - DuckDuckGo Lite search results

All functions are designed to fail gracefully and return empty lists on error
so the ML pipeline is never blocked by a network failure.
"""

import logging
import time
import random
import re
from typing import List, Optional
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

from app.models.schemas import MarketSignal
from app.services.nlp_engine import analyze_sentiment

logger = logging.getLogger(__name__)

# ─── HTTP Session ─────────────────────────────────────────────────────────────

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_SESSION = requests.Session()
_SESSION.headers.update(_HEADERS)
_TIMEOUT = 8  # seconds


def _safe_get(url: str, params: Optional[dict] = None, is_json: bool = False):
    """Perform a GET request, returning None on any error."""
    try:
        time.sleep(random.uniform(0.3, 0.8))  # polite delay
        resp = _SESSION.get(url, params=params, timeout=_TIMEOUT)
        resp.raise_for_status()
        return resp.json() if is_json else resp
    except Exception as exc:
        logger.warning("Scraper GET failed [%s]: %s", url, exc)
        return None


# ─── Reddit Scraper ───────────────────────────────────────────────────────────

def scrape_reddit(query: str, limit: int = 5) -> List[MarketSignal]:
    """
    Use Reddit's public JSON API to search for posts related to the query.
    No authentication required for read-only access to public subreddits.
    """
    signals: List[MarketSignal] = []
    subreddits = ["startups", "entrepreneur", "SideProject", "business"]

    for subreddit in subreddits[:2]:
        url = f"https://www.reddit.com/r/{subreddit}/search.json"
        params = {"q": query, "sort": "relevance", "limit": limit, "restrict_sr": "true", "t": "year"}
        data = _safe_get(url, params=params, is_json=True)

        if not data:
            continue

        try:
            posts = data.get("data", {}).get("children", [])
            for post in posts[:3]:
                p = post.get("data", {})
                title = p.get("title", "").strip()
                selftext = p.get("selftext", "").strip()[:300]
                score = p.get("score", 0)
                permalink = p.get("permalink", "")

                if not title:
                    continue

                snippet = selftext if selftext else f"Reddit post with {score} upvotes."
                sentiment_detail = analyze_sentiment(title + " " + snippet)

                signals.append(MarketSignal(
                    source=f"Reddit r/{subreddit}",
                    title=title,
                    snippet=snippet,
                    sentiment=sentiment_detail.label,
                    url=f"https://reddit.com{permalink}"
                ))
        except Exception as exc:
            logger.warning("Reddit parse error: %s", exc)

    return signals


# ─── DuckDuckGo Lite Scraper ─────────────────────────────────────────────────

def scrape_ddg_news(query: str, limit: int = 5) -> List[MarketSignal]:
    """
    Scrape DuckDuckGo Lite HTML for news snippets related to the startup idea.
    DuckDuckGo Lite is lightweight and bot-friendly.
    """
    signals: List[MarketSignal] = []
    search_query = f"{query} startup market 2024"
    url = "https://lite.duckduckgo.com/lite/"
    params = {"q": search_query, "kl": "us-en"}

    resp = _safe_get(url, params=params)
    if not resp:
        return signals

    try:
        soup = BeautifulSoup(resp.text, "lxml")
        results = soup.find_all("a", class_="result-link")[:limit]

        for link_tag in results:
            title = link_tag.get_text(strip=True)
            href = link_tag.get("href", "")

            # Sibling snippet
            snippet_tag = link_tag.find_next("td", class_="result-snippet")
            snippet = snippet_tag.get_text(strip=True) if snippet_tag else title[:120]

            if not title:
                continue

            sentiment_detail = analyze_sentiment(title + " " + snippet)
            signals.append(MarketSignal(
                source="DuckDuckGo News",
                title=title[:200],
                snippet=snippet[:300],
                sentiment=sentiment_detail.label,
                url=href or None,
            ))
    except Exception as exc:
        logger.warning("DDG scrape parse error: %s", exc)

    return signals


# ─── Product Hunt Scraper ─────────────────────────────────────────────────────

def scrape_product_hunt(query: str, limit: int = 4) -> List[MarketSignal]:
    """
    Scrape Product Hunt search results for similar products.
    Product Hunt is publicly accessible.
    """
    signals: List[MarketSignal] = []
    url = f"https://www.producthunt.com/search?q={quote_plus(query)}"
    resp = _safe_get(url)

    if not resp:
        return signals

    try:
        soup = BeautifulSoup(resp.text, "lxml")

        # Product Hunt renders SSR cards — look for item links
        product_cards = soup.find_all("div", attrs={"data-test": re.compile(r"post-item")})
        if not product_cards:
            # Fallback: grab any links with typical PH structure
            product_cards = soup.select("div[class*='item']")[:limit]

        for card in product_cards[:limit]:
            title_tag = card.find(["h3", "h2", "strong"])
            desc_tag = card.find("p")
            title = title_tag.get_text(strip=True) if title_tag else ""
            snippet = desc_tag.get_text(strip=True) if desc_tag else ""

            if not title:
                continue

            sentiment_detail = analyze_sentiment(title + " " + snippet)
            signals.append(MarketSignal(
                source="Product Hunt",
                title=title[:200],
                snippet=snippet[:300],
                sentiment=sentiment_detail.label,
                url=url,
            ))
    except Exception as exc:
        logger.warning("Product Hunt parse error: %s", exc)

    return signals


# ─── Aggregator ───────────────────────────────────────────────────────────────

def fetch_market_signals(idea: str, limit_per_source: int = 3) -> List[MarketSignal]:
    """
    Sync wrapper — delegates to async scraper (cache + retries + fallbacks).
    """
    import asyncio
    from app.services.scraper_async import fetch_market_signals_async

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(
                    asyncio.run,
                    fetch_market_signals_async(idea, limit_per_source),
                ).result()
        return loop.run_until_complete(
            fetch_market_signals_async(idea, limit_per_source)
        )
    except RuntimeError:
        return asyncio.run(fetch_market_signals_async(idea, limit_per_source))


# ─── Market Saturation Calculator ────────────────────────────────────────────

def compute_market_saturation(signals: List[MarketSignal], idea: str) -> float:
    """
    Estimate market saturation (0–100) based on:
    - Number of signals found (more signals → more crowded market)
    - Ratio of neutral/positive sentiments (high positivity → attractive but crowded)
    - Keyword overlap with known high-saturation domains
    """
    HIGH_SATURATION_DOMAINS = [
        "food delivery", "ride sharing", "social network",
        "photo sharing", "task management", "todo", "note taking",
        "dating app", "messaging", "video streaming", "music streaming",
        "job board", "freelance marketplace", "recipe", "weather",
    ]

    idea_lower = idea.lower()
    domain_hit = sum(1 for d in HIGH_SATURATION_DOMAINS if d in idea_lower)

    # Base saturation from signal count
    signal_factor = min(len(signals) / 10.0, 1.0) * 40  # 0–40

    # Domain factor
    domain_factor = min(domain_hit * 15, 30)  # 0–30

    # Sentiment factor: many positive signals = competitive market
    if signals:
        positive = sum(1 for s in signals if s.sentiment == "Positive")
        sentiment_factor = (positive / len(signals)) * 30  # 0–30
    else:
        sentiment_factor = 15  # neutral default

    saturation = signal_factor + domain_factor + sentiment_factor
    return round(min(max(saturation, 5.0), 95.0), 2)
