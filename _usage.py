"""
dir_src/director/_usage.py
==========================
Per-task usage accumulator. The gateway opens a scope before kicking off a
scene; every Director LLM call inside that scope adds its token counts to a
shared dict. The gateway reads totals after the scene finishes and writes
them to the AuraQuery row.

Uses contextvars so it survives across asyncio boundaries (nodes.py, graph
callbacks, bg tasks that await inside the scope). No thread locks needed —
contextvars give each task its own copy of the var reference, but the dict
object inside is shared by whoever has it.
"""
from __future__ import annotations

import contextvars
import logging
from typing import Any

log = logging.getLogger("aura.usage")

# Per-model cost table. Rough values; the actual rate card lives elsewhere.
# Rates in cents per 1M tokens — adjust as providers change pricing.
_COST_PER_M_TOKENS: dict[str, tuple[float, float]] = {
    # ── OpenAI ─────────────────────────
    "gpt-4o-mini":           (15.0,  60.0),       # $0.15 in / $0.60 out per 1M
    "gpt-4o":                (500.0, 1500.0),
    "gpt-4-turbo":           (1000.0, 3000.0),
    # ── OpenRouter DeepSeek (2026-11-11 primary Director) ─────
    "deepseek/deepseek-v3.2":     (26.0, 38.0),   # $0.26 in / $0.38 out per 1M
    "deepseek/deepseek-v3.2-exp": (27.0, 41.0),
    # ── OpenRouter Muse-Spark (fallback / "deep" tier) ─────
    "meta/muse-spark-open":       (60.0, 180.0),  # OpenRouter catalog slug
    "muse-spark-816b-a42b":       (60.0, 180.0),  # legacy label (kept for old data)
    # ── Anthropic ─────────────────────
    "claude-haiku-4-5-20251001":  (80.0, 400.0),         # $0.80 in / $4.00 out per 1M
    "claude-sonnet-4-6":          (300.0, 1500.0),       # $3 in / $15 out — PRIMARY Director 2026-11-12
    "claude-opus-4-7":            (1500.0, 7500.0),      # $15 in / $75 out — hero scenes only
    # ── Together / open ───────────────
    "MiniMaxAI/MiniMax-M3.1-Flash": (10.0, 30.0),
    "MiniMaxAI/MiniMax-M3":         (20.0, 60.0),
    # Default fallback for unknown models (conservative mid-tier)
    "_default":              (50.0, 150.0),
}


def _estimate_cost_cents(model: str, tokens_in: int, tokens_out: int) -> int:
    """Return rough cost in cents (int, rounded up at the hundredth)."""
    rates = _COST_PER_M_TOKENS.get(model) or _COST_PER_M_TOKENS["_default"]
    in_rate, out_rate = rates
    cost = (tokens_in / 1_000_000) * in_rate + (tokens_out / 1_000_000) * out_rate
    return max(0, int(round(cost)))


# Audit top-10 #6: ContextVar holds a STACK of accumulators so a nested
# start() doesn't clobber the outer scope. `start()` pushes; `pop()` removes
# the top; `read()` returns the top. Backward-compatible: callers who don't
# pop still work — they just leak one entry on the task's ContextVar, which
# dies with the task. No cross-task leak because ContextVars copy by task.
_var: contextvars.ContextVar[list[dict] | None] = contextvars.ContextVar("aura_usage", default=None)


def _fresh_acc() -> dict:
    return {
        "prompt_tokens":     0,
        "completion_tokens": 0,
        "total_tokens":      0,
        "cost_cents":        0,
        "call_count":        0,
        "by_model":          {},
    }


def start() -> dict:
    """Begin a usage scope. Pushes a fresh accumulator onto the task-local
    stack and returns it. Previous scope (if any) is preserved beneath it."""
    acc = _fresh_acc()
    stack = _var.get()
    if stack is None:
        _var.set([acc])
    else:
        stack.append(acc)
    return acc


def pop() -> dict | None:
    """Pop and return the top-of-stack accumulator. No-op if stack is empty."""
    stack = _var.get()
    if not stack:
        return None
    top = stack.pop()
    if not stack:
        _var.set(None)
    return top


def record(model: str | None, prompt_tokens: int, completion_tokens: int) -> None:
    """Record one LLM call's token usage into the top-of-stack scope."""
    stack = _var.get()
    acc = stack[-1] if stack else None
    if acc is None:
        return
    m = model or "unknown"
    acc["prompt_tokens"]     += int(prompt_tokens or 0)
    acc["completion_tokens"] += int(completion_tokens or 0)
    acc["total_tokens"]      += int(prompt_tokens or 0) + int(completion_tokens or 0)
    cents = _estimate_cost_cents(m, prompt_tokens, completion_tokens)
    acc["cost_cents"]        += cents
    acc["call_count"]        += 1
    by = acc["by_model"].setdefault(m, {"in": 0, "out": 0, "cost": 0, "calls": 0})
    by["in"]    += int(prompt_tokens or 0)
    by["out"]   += int(completion_tokens or 0)
    by["cost"]  += cents
    by["calls"] += 1


def record_response(model: str | None, resp: Any) -> None:
    """Convenience wrapper: pull `.usage.prompt_tokens` + `completion_tokens`
    from an OpenAI-SDK-shaped response and record them. Safe on bad input."""
    try:
        usage = getattr(resp, "usage", None)
        if usage is None:
            return
        pin  = int(getattr(usage, "prompt_tokens",     0) or 0)
        pout = int(getattr(usage, "completion_tokens", 0) or 0)
        record(model, pin, pout)
    except Exception as e:
        log.debug("[usage] record_response failed (non-fatal): %s", e)


def read() -> dict | None:
    """Return the top-of-stack accumulator dict (or None if no scope).
    Caller can read `.cost_cents`, `.prompt_tokens`, etc. Do not mutate."""
    stack = _var.get()
    return stack[-1] if stack else None
