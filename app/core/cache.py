"""
app/core/cache.py — Multi-tier caching layer.

Priority: Redis (if enabled) → In-memory TTL cache (cachetools) → No cache.

The Redis client is optional: if Redis is unreachable or not configured,
the system transparently falls back to in-memory caching so the API
never fails due to a missing cache backend.

Usage:
    from app.core.cache import cache
    await cache.get("key")
    await cache.set("key", value, ttl=3600)
    await cache.delete("key")
    cache.invalidate_prefix("scraper:")
"""

import asyncio
import hashlib
import json
import logging
import time
from typing import Any, Optional

from cachetools import TTLCache

from app.core.config import settings

logger = logging.getLogger(__name__)

# ─── In-Memory Cache ──────────────────────────────────────────────────────────
# maxsize=512 means at most 512 unique keys; TTL applied at write time
_MEMORY_CACHE: TTLCache = TTLCache(maxsize=512, ttl=settings.CACHE_TTL_SECONDS)


def _make_key(key: str) -> str:
    """Normalize cache keys to a fixed-length hash-prefixed string."""
    return f"siv:{hashlib.sha256(key.encode()).hexdigest()[:16]}:{key[:64]}"


# ─── Redis Client (lazy, optional) ────────────────────────────────────────────
_redis_client = None


def _get_redis():
    """Lazy-initialize Redis client, return None if unavailable."""
    global _redis_client
    if not settings.USE_REDIS:
        return None
    if _redis_client is not None:
        return _redis_client
    try:
        import redis as redis_lib
        client = redis_lib.Redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()  # test connection
        _redis_client = client
        logger.info("Redis cache connected at %s", settings.REDIS_URL)
    except Exception as exc:
        logger.warning("Redis unavailable (%s) — using in-memory cache", exc)
        _redis_client = None
    return _redis_client


# ─── Cache API ────────────────────────────────────────────────────────────────

class CacheLayer:
    """
    Unified async cache interface with Redis → memory fallback.
    All serialization uses JSON to ensure cross-process compatibility.
    """

    def __init__(self):
        self._hits = 0
        self._misses = 0
        self._start = time.time()

    # ── Read ──────────────────────────────────────────────────────────────────

    async def get(self, key: str) -> Optional[Any]:
        full_key = _make_key(key)

        # 1. Try Redis
        r = _get_redis()
        if r is not None:
            try:
                raw = r.get(full_key)
                if raw is not None:
                    self._hits += 1
                    return json.loads(raw)
            except Exception as exc:
                logger.debug("Redis GET error: %s", exc)

        # 2. Try in-memory
        value = _MEMORY_CACHE.get(full_key)
        if value is not None:
            self._hits += 1
            return value

        self._misses += 1
        return None

    # ── Write ─────────────────────────────────────────────────────────────────

    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        full_key = _make_key(key)
        effective_ttl = ttl or settings.CACHE_TTL_SECONDS

        # 1. Write to Redis
        r = _get_redis()
        if r is not None:
            try:
                r.setex(full_key, effective_ttl, json.dumps(value, default=str))
            except Exception as exc:
                logger.debug("Redis SET error: %s", exc)

        # 2. Write to in-memory (create a TTL-keyed entry)
        # cachetools TTLCache uses global TTL; we write with the key regardless
        try:
            _MEMORY_CACHE[full_key] = value
        except ValueError:
            pass  # maxsize exceeded — cache eviction handled automatically

    # ── Delete ────────────────────────────────────────────────────────────────

    async def delete(self, key: str) -> None:
        full_key = _make_key(key)
        r = _get_redis()
        if r is not None:
            try:
                r.delete(full_key)
            except Exception:
                pass
        _MEMORY_CACHE.pop(full_key, None)

    # ── Prefix invalidation ───────────────────────────────────────────────────

    def invalidate_prefix(self, prefix: str) -> int:
        """Remove all in-memory keys whose raw key starts with prefix."""
        to_delete = [k for k in list(_MEMORY_CACHE.keys()) if prefix in k]
        for k in to_delete:
            _MEMORY_CACHE.pop(k, None)
        logger.info("Cache invalidated %d keys with prefix '%s'", len(to_delete), prefix)
        return len(to_delete)

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total else 0,
            "memory_keys": len(_MEMORY_CACHE),
            "redis_enabled": settings.USE_REDIS,
            "redis_connected": _get_redis() is not None,
            "uptime_seconds": round(time.time() - self._start, 1),
        }


# Global cache instance
cache = CacheLayer()


# ─── Cache Key Builders ───────────────────────────────────────────────────────

def scraper_cache_key(query: str) -> str:
    return f"scraper:{query.lower().strip()}"

def nlp_cache_key(text: str) -> str:
    return f"nlp:{text.lower().strip()}"

def analysis_cache_key(idea: str, category: Optional[str] = None) -> str:
    suffix = category or "auto"
    return f"analysis:{idea.lower().strip()}:{suffix}"
