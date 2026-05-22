"""Cache layer unit tests."""

import pytest
from app.core.cache import cache, scraper_cache_key


@pytest.mark.asyncio
async def test_cache_set_get():
    key = "test:cache:key"
    await cache.delete(key)
    await cache.set(key, {"value": 42}, ttl=60)
    result = await cache.get(key)
    assert result == {"value": 42}


@pytest.mark.asyncio
async def test_scraper_cache_key_stable():
    k1 = scraper_cache_key("AI Fitness App")
    k2 = scraper_cache_key("ai fitness app")
    assert k1 == k2
