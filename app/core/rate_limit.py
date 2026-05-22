"""
Rate limiting via slowapi — Redis-backed when USE_REDIS=true, else in-memory.
"""

from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import settings


def _storage_uri() -> str:
    if settings.USE_REDIS:
        return settings.REDIS_URL
    return "memory://"


limiter = Limiter(
    key_func=get_remote_address,
    storage_uri=_storage_uri(),
    enabled=settings.RATE_LIMIT_ENABLED,
)
