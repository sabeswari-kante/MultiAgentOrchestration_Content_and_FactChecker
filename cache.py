
import hashlib
import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

CACHE_DIR = os.getenv("CACHE_DIR", ".cache/llm_responses")
DEFAULT_TTL = int(os.getenv("CACHE_TTL_SECONDS", 86_400))   # 24 h



try:
    import diskcache as dc
    _DISKCACHE_AVAILABLE = True
except ImportError:
    _DISKCACHE_AVAILABLE = False
    logger.warning("diskcache not installed — using in-memory fallback. "
                   "Run:  pip install diskcache")


class InMemoryCache:
    """Minimal in-memory fallback (no persistence, no TTL enforcement)."""

    def __init__(self):
        self._store: dict[str, Any] = {}

    def get(self, key: str) -> Optional[Any]:
        return self._store.get(key)

    def set(self, key: str, value: Any, ttl: int = DEFAULT_TTL) -> None:
        self._store[key] = value

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    @property
    def backend(self) -> str:
        return "in-memory"


class DiskCacheBackend:
    """Thin wrapper around diskcache.Cache."""

    def __init__(self, directory: str = CACHE_DIR, ttl: int = DEFAULT_TTL):
        os.makedirs(directory, exist_ok=True)
        self._cache = dc.Cache(directory)
        self._default_ttl = ttl

    def get(self, key: str) -> Optional[Any]:
        return self._cache.get(key)                 # returns None on miss

    def set(self, key: str, value: Any, ttl: int = DEFAULT_TTL) -> None:
        self._cache.set(key, value, expire=ttl)

    def delete(self, key: str) -> None:
        self._cache.delete(key)

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)

    @property
    def backend(self) -> str:
        return f"diskcache @ {CACHE_DIR}"



_cache_instance: Optional[Any] = None


def get_cache():
    """Return the singleton cache instance (DiskCache or in-memory fallback)."""
    global _cache_instance
    if _cache_instance is None:
        if _DISKCACHE_AVAILABLE:
            _cache_instance = DiskCacheBackend()
            logger.info("Cache backend: DiskCache (%s)", CACHE_DIR)
        else:
            _cache_instance = InMemoryCache()
            logger.info("Cache backend: in-memory fallback")
    return _cache_instance


def make_cache_key(*parts: str) -> str:
    """
    Deterministic SHA-256 key from arbitrary string parts.

    Example:
        key = make_cache_key("researcher", prompt_text, "mistral-small-latest")
    """
    combined = "\n---\n".join(parts)
    return hashlib.sha256(combined.encode()).hexdigest()


def cached_llm_call(
    cache,
    cache_key: str,
    llm_fn,
    ttl: int = DEFAULT_TTL,
) -> Any:
    """
    Wrapper: return cached result if available, else call llm_fn() and cache it.

    Args:
        cache      : cache instance from get_cache()
        cache_key  : unique key (use make_cache_key)
        llm_fn     : zero-argument callable that returns the LLM response string
        ttl        : seconds to keep cached value

    Returns:
        The LLM response string (from cache or fresh call).
    """
    cached = cache.get(cache_key)
    if cached is not None:
        logger.debug("Cache HIT  key=%s", cache_key[:12])
        return cached

    logger.debug("Cache MISS key=%s — calling LLM", cache_key[:12])
    result = llm_fn()
    cache.set(cache_key, result, ttl=ttl)
    return result