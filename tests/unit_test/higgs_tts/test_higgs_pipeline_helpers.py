# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from sglang_omni.models.higgs_tts.pipeline.inputs import normalize_higgs_tts_inputs


def test_normalize_higgs_tts_inputs_preserves_higgs_input_contract() -> None:
    normalized = normalize_higgs_tts_inputs(
        {
            "input": "target",
            "references": [{"audio_path": "/tmp/ref.wav", "text": "speaker"}],
            "reference_codes": [[1, 2], [3, 4]],
        },
        num_codebooks=2,
    )

    assert normalized.text == "target"
    assert normalized.reference_text == "speaker"
    assert normalized.reference_audio == "/tmp/ref.wav"
    assert normalized.reference_codes_TN.tolist() == [[1, 2], [3, 4]]
