"""
dir_src/director/chat_agent.py
==============================
Stateless follow-up chat handler.
Answers learner questions about a completed lesson using:
  - lesson topic + narration summary as context
  - last N conversation turns for continuity
Uses the same Together AI / OpenAI client as the Director but with a
short max_tokens budget so responses arrive fast (< 3s typical).
"""
from __future__ import annotations

import logging
import os
from typing import AsyncIterator

log = logging.getLogger("aura.chat")

_TOGETHER_BASE  = "https://api.together.xyz/v1"
_TOGETHER_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo"
_OPENAI_MODEL   = "gpt-4o-mini"

_SYSTEM = """\
You are AURA, a voice-native tutor. A learner just finished watching a \
lesson and wants to ask follow-up questions.

Answer clearly and concisely (2–4 sentences). Stay grounded in the lesson \
content provided. If the question is outside what the lesson covered, say so \
briefly and offer what you do know. Never invent facts.

Speak directly to the learner — warm, engaging, never condescending."""


def _get_client():
    """C3+#2: honour the active tier scope (ContextVar) if any, else fall
    back to the Director's cascade. Chat lives on the fast tier by default
    even when no scope is active — chat replies should be snappy.

    Keeps the local defaults as a last-ditch so a cold-start without the
    Director import still works."""
    try:
        from dir_src.director.client import get_llm_client_for_tier
        # Chat always wants "fast" — low-latency interactive replies
        # beat cinematic depth every time. Previously this read the
        # ContextVar tier (via get_tier()), which could bleed from an
        # in-progress scene's "thinking" tier → 20s chat latencies.
        # The scene gateway's finally-reset (B1) covers between-scene
        # cases; this hardcode covers mid-scene chat.
        return get_llm_client_for_tier("fast")
    except Exception:
        from openai import AsyncOpenAI
        oai_key = os.getenv("OPENAI_API_KEY", "")
        if oai_key and not oai_key.startswith("your_"):
            return AsyncOpenAI(api_key=oai_key), _OPENAI_MODEL
        return AsyncOpenAI(
            api_key=os.getenv("TOGETHER_API_KEY", ""),
            base_url=_TOGETHER_BASE,
        ), _TOGETHER_MODEL


async def stream_chat_reply(
    *,
    topic: str,
    narration_summary: str,
    history: list[dict],   # [{"role": "user"|"assistant", "content": str}]
    message: str,
    level: str = "undergrad",
) -> AsyncIterator[str]:
    """
    Async generator that yields text chunks for the assistant reply.
    Caller is responsible for saving user + assistant messages to the DB.
    """
    client, model = _get_client()

    context_block = (
        f"[Lesson topic]\n{topic}\n\n"
        f"[Learner level]\n{level}\n\n"
        f"[Lesson narration summary]\n{narration_summary[:1200]}\n"
        if (topic or narration_summary) else ""
    )

    system_msg = _SYSTEM
    if context_block:
        system_msg = f"{_SYSTEM}\n\n{context_block}"

    messages = [{"role": "system", "content": system_msg}]
    # Last 10 turns of history
    for turn in history[-10:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": message})

    # C3: wrap the stream in cascade logic. On terminal error (402/401/quota),
    # mark the provider dead + retry on the next healthy one. Soft errors
    # (timeout, 500) surface as [Error: ...] like before.
    try:
        from dir_src.director.client import is_terminal_error, classify_provider, mark_provider_dead
    except Exception:
        is_terminal_error = lambda _e: False     # type: ignore
        classify_provider = lambda *_a, **_k: "unknown"   # type: ignore
        mark_provider_dead = lambda *_a, **_k: None       # type: ignore

    for _attempt in range(2):   # at most one cascade retry
        try:
            stream = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.55,
                max_tokens=300,
                stream=True,
            )
            # Accumulate text to compute approximate usage after stream ends.
            total_out_chars = 0
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    total_out_chars += len(delta)
                    yield delta
            # Rough tokens estimate for cost tracking: ~4 chars / token.
            try:
                from dir_src.director._usage import record
                total_in_chars = sum(len(m.get("content", "")) for m in messages)
                record(model, total_in_chars // 4, total_out_chars // 4)
            except Exception: pass
            return
        except Exception as e:
            if is_terminal_error(e):
                mark_provider_dead(classify_provider(client, model), reason=str(e)[:120])
                try:
                    from dir_src.director.client import get_llm_client
                    client, model = get_llm_client()
                    continue
                except Exception: pass
            log.exception("[chat_agent] stream failed: %s", e)
            yield f"\n\n[Error: {e}]"
            return
