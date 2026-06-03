# SPDX-License-Identifier: Apache-2.0
"""Input normalization for the Higgs TTS stage boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from sglang_omni.models.higgs_tts.utils import to_codes_TN


@dataclass(frozen=True)
class HiggsNormalizedInput:
    text: Any
    reference_text: str | None
    reference_audio: Any | None
    reference_codes_TN: torch.Tensor | None


def normalize_higgs_tts_inputs(
    inputs: Any,
    *,
    num_codebooks: int,
) -> HiggsNormalizedInput:
    """Normalize Higgs request input variants without changing legacy semantics."""
    inputs = inputs or {}
    if isinstance(inputs, str):
        inputs = {"text": inputs}

    raw_refs = inputs.get("references")
    if raw_refs and isinstance(raw_refs, list):
        first = raw_refs[0]
        if isinstance(first, dict):
            inputs = dict(inputs)
            if first.get("text") and not inputs.get("reference_text"):
                inputs["reference_text"] = first["text"]
            if inputs.get("reference_audio") is None:
                if "bytes" in first or "base64" in first or "data" in first:
                    inputs["reference_audio"] = first
                else:
                    inputs["reference_audio"] = first.get("audio_path") or first.get(
                        "path"
                    )

    return HiggsNormalizedInput(
        text=inputs.get("input") or inputs.get("text") or "",
        reference_text=inputs.get("reference_text") or None,
        reference_audio=inputs.get("reference_audio"),
        reference_codes_TN=to_codes_TN(inputs.get("reference_codes"), num_codebooks),
    )


__all__ = ["HiggsNormalizedInput", "normalize_higgs_tts_inputs"]
