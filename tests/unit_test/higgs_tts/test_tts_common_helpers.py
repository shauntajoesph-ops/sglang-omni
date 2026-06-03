# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from sglang_omni.models.tts_common.sampling import build_normalized_sampling_params
from sglang_omni.models.tts_common.usage import build_token_usage


def test_build_token_usage_omits_empty_usage() -> None:
    assert build_token_usage() is None


def test_build_token_usage_counts_and_rounds_engine_time() -> None:
    assert build_token_usage(
        prompt_tokens=3,
        completion_tokens=4,
        engine_time_s=0.1234567,
    ) == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
        "engine_time_s": 0.123457,
    }


def test_build_normalized_sampling_params_preserves_higgs_fields() -> None:
    sampling_params = build_normalized_sampling_params(
        max_new_tokens=77,
        temperature=0.55,
        top_p=0.91,
        top_k=6,
        seed=333,
    )

    assert sampling_params.max_new_tokens == 77
    assert sampling_params.temperature == 0.55
    assert sampling_params.top_p == 0.91
    assert sampling_params.top_k == 6
    assert sampling_params.sampling_seed == 333
    assert sampling_params.stop_strs == []
    assert sampling_params.stop_regex_strs == []
