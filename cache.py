"""
dir_src/director/cache.py
=========================
Redis-backed recipe cache for run_orchestrator().

Cache key  : sha256 of (topic, lang, level, exam_target, subject, standard)
Cache value: JSON blob  {"ws_send": [...], "recipe": {...} | null}
TTL        : 1 hour (hot topics stay warm; stale lessons evict automatically)

Fails open: if Redis is not configured or unreachable every call is a miss.
Set REDIS_URL in .env to enable (e.g. redis://localhost:6379/0).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

log = logging.getLogger("aura.cache")

_TTL = 3600  # 1 hour


def _make_key(
    topic: str,
    lang: str,
    level: str,
    exam_target: str,
    subject: str | None,
    standard: str | None,
    soul_id: str | None = None,
    duration_pref: str = "standard",
    duration_target_s: int | None = None,
    socratic: bool = False,
    debate_mode: bool = False,
    compression_level: int = 2,
    knowledge_year: int | None = None,
) -> str:
    raw = json.dumps(
        {
            "topic":             topic.strip().lower().rstrip("?.!,;:"),
            "lang":              lang,
            "level":             level,
            "exam_target":       exam_target,
            "subject":           subject,
            "standard":          standard,
            "soul_id":           soul_id,
            "duration_pref":     duration_pref,
            "duration_target_s": duration_target_s,
            "socratic":          socratic,
            "debate_mode":       debate_mode,
            "compression_level": compression_level,
            "knowledge_year":    knowledge_year,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(raw.encode()).hexdigest()[:24]
    return f"aura:recipe:{digest}"


# ── Redis client singleton ────────────────────────────────────────────────────

_client = None
_client_checked = False


def _get_client():
    global _client, _client_checked
    if _client_checked:
        return _client
    _client_checked = True
    url = os.getenv("REDIS_URL", "")
    if not url:
        return None
    try:
        import redis.asyncio as aioredis
        _client = aioredis.from_url(url, decode_responses=True, socket_connect_timeout=2)
        log.info("Redis cache enabled: %s", url)
    except Exception as e:
        log.warning("Redis cache disabled (import error): %s", e)
        _client = None
    return _client


# ── Public API ────────────────────────────────────────────────────────────────

async def get_cached(key: str) -> tuple[list[dict], Any] | None:
    """
    Return (ws_send, recipe_dict) from cache, or None on miss / error.
    recipe_dict may be None if the recipe was not cached.
    """
    client = _get_client()
    if client is None:
        return None
    try:
        raw = await client.get(key)
        if raw is None:
            return None
        blob = json.loads(raw)
        return blob["ws_send"], blob.get("recipe")
    except Exception as e:
        log.debug("Cache get error: %s", e)
        return None


async def set_cached(key: str, ws_send: list[dict], recipe_dict: dict | None) -> None:
    """Store (ws_send, recipe_dict) in cache with TTL. Fails silently."""
    client = _get_client()
    if client is None:
        return
    try:
        blob = json.dumps({"ws_send": ws_send, "recipe": recipe_dict})
        await client.setex(key, _TTL, blob)
    except Exception as e:
        log.debug("Cache set error: %s", e)


async def invalidate(key: str) -> None:
    """Delete a cache entry. Fails silently."""
    client = _get_client()
    if client is None:
        return
    try:
        await client.delete(key)
    except Exception:
        pass


def make_key(
    topic: str,
    lang: str,
    level: str,
    exam_target: str,
    subject: str | None,
    standard: str | None,
    soul_id: str | None = None,
    duration_pref: str = "standard",
    duration_target_s: int | None = None,
    socratic: bool = False,
    debate_mode: bool = False,
    compression_level: int = 2,
    knowledge_year: int | None = None,
) -> str:
    return _make_key(topic, lang, level, exam_target, subject, standard, soul_id, duration_pref, duration_target_s, socratic, debate_mode, compression_level, knowledge_year)
