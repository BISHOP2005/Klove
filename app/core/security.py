"""
app/core/security.py — API key authentication middleware.

When API_KEY_ENABLED=true, every request must include:
    X-API-Key: <your-secret-key>

Public endpoints (health, root, docs) are excluded automatically.
The API key is validated in constant time to prevent timing attacks.
"""

import hmac
import logging
from typing import Optional

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings

logger = logging.getLogger(__name__)

# Header name clients must use
_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# Endpoints that don't require API key authentication
PUBLIC_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json"}


def _constant_time_compare(a: str, b: str) -> bool:
    """Compare two strings in constant time to prevent timing attacks."""
    return hmac.compare_digest(a.encode(), b.encode())


async def verify_api_key(api_key: Optional[str] = Security(_API_KEY_HEADER)) -> Optional[str]:
    """
    FastAPI dependency for API key authentication.

    Usage:
        @router.post("/endpoint", dependencies=[Depends(verify_api_key)])
    or globally:
        app.include_router(router, dependencies=[Depends(verify_api_key)])
    """
    if not settings.API_KEY_ENABLED:
        return None  # auth disabled — allow all

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing X-API-Key header. Obtain your key from the system administrator.",
        )

    if not _constant_time_compare(api_key, settings.API_KEY):
        logger.warning("Invalid API key attempt with key prefix: %s...", api_key[:4])
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )

    return api_key


def sanitize_input(text: str, max_length: int = 1000) -> str:
    """
    Basic input sanitization:
    - Strip leading/trailing whitespace
    - Truncate to max_length
    - Remove null bytes and control characters
    - Normalize unicode
    """
    import unicodedata
    import re

    if not text:
        return ""

    # Remove null bytes and other control chars (except tab/newline)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Normalize unicode
    text = unicodedata.normalize("NFKC", text)

    # Strip and truncate
    text = text.strip()[:max_length]

    return text
