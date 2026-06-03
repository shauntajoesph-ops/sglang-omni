# SPDX-License-Identifier: Apache-2.0
"""Token usage payload helpers for TTS responses."""

from __future__ import annotations

from typing import Any


def build_token_usage(
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    engine_time_s: float = 0.0,
) -> dict[str, Any] | None:
    """Return OpenAI-style token usage, or ``None`` when nothing was measured."""
    if not (prompt_tokens or completion_tokens or engine_time_s):
        return None

    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if engine_time_s:
        usage["engine_time_s"] = round(engine_time_s, 6)
    return usage


__all__ = ["build_token_usage"]
