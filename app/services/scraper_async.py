"""
Async web intelligence layer — httpx + asyncio with retries, caching, and fallbacks.

Sources (primary): Reddit JSON, DuckDuckGo Lite, Product Hunt
Fallbacks: Hacker News Algolia API, Wikipedia REST summary
"""

import asyncio
import logging
import random
import re
from typing import List, Optional
from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from app.core.cache import cache, scraper_cache_key
from app.core.config import settings
from app.models.schemas import MarketSignal
from app.services.nlp_engine import analyze_sentiment

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def _signals_to_cache(signals: List[MarketSignal]) -> list:
    return [s.model_dump() for s in signals]


def _signals_from_cache(data: list) -> List[MarketSignal]:
    return [MarketSignal(**item) for item in data]


class AsyncScraper:
    """Concurrent HTTP scraper with shared async client."""

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers=_HEADERS,
                timeout=httpx.Timeout(settings.SCRAPER_TIMEOUT),
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        reraise=True,
    )
    async def _get(
        self,
        url: str,
        params: Optional[dict] = None,
        *,
        json_response: bool = False,
    ):
        await asyncio.sleep(random.uniform(
            settings.SCRAPER_DELAY_MIN,
            settings.SCRAPER_DELAY_MAX,
        ))
        client = await self._get_client()
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp.json() if json_response else resp

    async def scrape_reddit(self, query: str, limit: int = 5) -> List[MarketSignal]:
        signals: List[MarketSignal] = []
        subreddits = ["startups", "entrepreneur", "SideProject"]

        async def _one_sub(subreddit: str):
            url = f"https://www.reddit.com/r/{subreddit}/search.json"
            params = {
                "q": query,
                "sort": "relevance",
                "limit": limit,
                "restrict_sr": "true",
                "t": "year",
            }
            try:
                data = await self._get(url, params=params, json_response=True)
            except Exception as exc:
                logger.warning("Reddit scrape failed r/%s: %s", subreddit, exc)
                return []
            out: List[MarketSignal] = []
            for post in data.get("data", {}).get("children", [])[:3]:
                p = post.get("data", {})
                title = p.get("title", "").strip()
                if not title:
                    continue
                snippet = (p.get("selftext", "") or "")[:300]
                if not snippet:
                    snippet = f"Reddit post with {p.get('score', 0)} upvotes."
                sent = analyze_sentiment(title + " " + snippet)
                out.append(MarketSignal(
                    source=f"Reddit r/{subreddit}",
                    title=title,
                    snippet=snippet,
                    sentiment=sent.label,
                    url=f"https://reddit.com{p.get('permalink', '')}",
                ))
            return out

        results = await asyncio.gather(
            *[_one_sub(s) for s in subreddits[:2]],
            return_exceptions=True,
        )
        for r in results:
            if isinstance(r, list):
                signals.extend(r)
        return signals

    async def scrape_ddg(self, query: str, limit: int = 5) -> List[MarketSignal]:
        signals: List[MarketSignal] = []
        search_query = f"{query} startup market 2024"
        try:
            resp = await self._get(
                "https://lite.duckduckgo.com/lite/",
                params={"q": search_query, "kl": "us-en"},
            )
            soup = BeautifulSoup(resp.text, "lxml")
            for link_tag in soup.find_all("a", class_="result-link")[:limit]:
                title = link_tag.get_text(strip=True)
                snippet_tag = link_tag.find_next("td", class_="result-snippet")
                snippet = snippet_tag.get_text(strip=True) if snippet_tag else title[:120]
                if title:
                    sent = analyze_sentiment(title + " " + snippet)
                    signals.append(MarketSignal(
                        source="DuckDuckGo News",
                        title=title[:200],
                        snippet=snippet[:300],
                        sentiment=sent.label,
                        url=link_tag.get("href"),
                    ))
        except Exception as exc:
            logger.warning("DDG scrape failed: %s", exc)
        return signals

    async def scrape_product_hunt(self, query: str, limit: int = 4) -> List[MarketSignal]:
        signals: List[MarketSignal] = []
        url = f"https://www.producthunt.com/search?q={quote_plus(query)}"
        try:
            resp = await self._get(url)
            soup = BeautifulSoup(resp.text, "lxml")
            cards = soup.find_all("div", attrs={"data-test": re.compile(r"post-item")})
            if not cards:
                cards = soup.select("div[class*='item']")[:limit]
            for card in cards[:limit]:
                title_tag = card.find(["h3", "h2", "strong"])
                desc_tag = card.find("p")
                title = title_tag.get_text(strip=True) if title_tag else ""
                snippet = desc_tag.get_text(strip=True) if desc_tag else ""
                if title:
                    sent = analyze_sentiment(title + " " + snippet)
                    signals.append(MarketSignal(
                        source="Product Hunt",
                        title=title[:200],
                        snippet=snippet[:300],
                        sentiment=sent.label,
                        url=url,
                    ))
        except Exception as exc:
            logger.warning("Product Hunt scrape failed: %s", exc)
        return signals

    async def scrape_hackernews_fallback(self, query: str, limit: int = 5) -> List[MarketSignal]:
        """Hacker News Algolia API — reliable JSON fallback."""
        signals: List[MarketSignal] = []
        try:
            data = await self._get(
                "https://hn.algolia.com/api/v1/search",
                params={"query": query, "tags": "story", "hitsPerPage": limit},
                json_response=True,
            )
            for hit in data.get("hits", [])[:limit]:
                title = hit.get("title", "")
                url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}"
                points = hit.get("points", 0)
                snippet = f"HN story with {points} points."
                sent = analyze_sentiment(title + " " + snippet)
                signals.append(MarketSignal(
                    source="Hacker News (fallback)",
                    title=title[:200],
                    snippet=snippet,
                    sentiment=sent.label,
                    url=url,
                ))
        except Exception as exc:
            logger.warning("HN fallback failed: %s", exc)
        return signals

    async def scrape_wikipedia_fallback(self, query: str) -> List[MarketSignal]:
        """Wikipedia REST summary for topic context."""
        signals: List[MarketSignal] = []
        term = query.split()[0] if query.split() else "startup"
        try:
            data = await self._get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote_plus(term)}",
                json_response=True,
            )
            title = data.get("title", term)
            extract = data.get("extract", "")[:300]
            if extract:
                sent = analyze_sentiment(extract)
                signals.append(MarketSignal(
                    source="Wikipedia (fallback)",
                    title=title,
                    snippet=extract,
                    sentiment=sent.label,
                    url=data.get("content_urls", {}).get("desktop", {}).get("page"),
                ))
        except Exception as exc:
            logger.debug("Wikipedia fallback skipped: %s", exc)
        return signals


_scraper = AsyncScraper()


async def fetch_market_signals_async(
    idea: str,
    limit_per_source: int = 3,
    *,
    use_cache: bool = True,
) -> List[MarketSignal]:
    """
    Aggregate market signals concurrently with cache and fallbacks.
    """
    query = idea[:60]
    cache_key = scraper_cache_key(query)

    if use_cache:
        cached = await cache.get(cache_key)
        if cached is not None:
            logger.info("Scraper cache HIT for query: %s", query[:40])
            return _signals_from_cache(cached)

    logger.info("Fetching market signals (async) for: %s", query[:60])

    reddit_coro = _scraper.scrape_reddit(query, limit=limit_per_source)
    ddg_coro = _scraper.scrape_ddg(query, limit=limit_per_source)
    ph_coro = _scraper.scrape_product_hunt(query, limit=limit_per_source)

    reddit, ddg, ph = await asyncio.gather(
        reddit_coro, ddg_coro, ph_coro,
        return_exceptions=True,
    )

    all_signals: List[MarketSignal] = []
    for batch in (reddit, ddg, ph):
        if isinstance(batch, list):
            all_signals.extend(batch)
        elif isinstance(batch, Exception):
            logger.warning("Scraper source error: %s", batch)

    if len(all_signals) < 2:
        logger.info("Primary sources sparse — activating fallbacks")
        hn, wiki = await asyncio.gather(
            _scraper.scrape_hackernews_fallback(query, limit=5),
            _scraper.scrape_wikipedia_fallback(query),
        )
        all_signals.extend(hn)
        all_signals.extend(wiki)

    result = all_signals[:12]

    if use_cache and result:
        await cache.set(
            cache_key,
            _signals_to_cache(result),
            ttl=settings.CACHE_SCRAPER_TTL,
        )

    logger.info("Total market signals: %d", len(result))
    return result
