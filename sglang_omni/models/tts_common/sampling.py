# SPDX-License-Identifier: Apache-2.0
"""SamplingParams construction for tokenizer-manager-bypassing TTS pipelines."""

from __future__ import annotations

from typing import Any

from sglang.srt.sampling.sampling_params import SamplingParams


def build_normalized_sampling_params(
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
) -> SamplingParams:
    """Build normalized sglang sampling params for custom TTS schedulers.

    Omni TTS stages create ``Req`` objects directly, so they do not pass through
    sglang's tokenizer manager normalization path.
    """
    sp_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
    }
    if top_p is not None:
        sp_kwargs["top_p"] = float(top_p)
    if top_k is not None:
        sp_kwargs["top_k"] = int(top_k)
    if seed is not None:
        sp_kwargs["sampling_seed"] = int(seed)

    sampling_params = SamplingParams(**sp_kwargs)
    # Custom omni TTS pipelines bypass tokenizer_manager.normalize().
    sampling_params.normalize(tokenizer=None)
    return sampling_params


__all__ = ["build_normalized_sampling_params"]
