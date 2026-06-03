# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import hashlib
import queue
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from sglang_omni.models.higgs_tts import request_builders, stages
from sglang_omni.models.higgs_tts.payload_types import HiggsTtsState
from sglang_omni.models.higgs_tts.utils import apply_delay_pattern
from sglang_omni.models.higgs_tts.vocoder_scheduler import (
    HiggsStreamingVocoderScheduler,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto import OmniRequest, StagePayload


# Keep this file import-compatible with the pre-refactor Higgs implementation.
# Helper-specific tests live in separate files so these golden cases can run
# against both baseline and refactored worktrees.
class _TraceAdapter:
    def __init__(self, _tokenizer: object) -> None:
        pass

    def build_prompt(
        self,
        text: str,
        *,
        num_ref_tokens: int,
        reference_text: str | None,
    ) -> list[int]:
        return [101, len(text), num_ref_tokens, len(reference_text or ""), 202]


def _patch_higgs_text_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stages, "resolve_checkpoint", lambda model_path: model_path)
    monkeypatch.setattr(stages.Tokenizer, "from_file", lambda _path: object())
    monkeypatch.setattr(
        stages,
        "PreTrainedTokenizerFast",
        lambda tokenizer_object: object(),
    )
    monkeypatch.setattr(stages, "HiggsTokenizerAdapter", _TraceAdapter)


def _payload(
    request_id: str,
    inputs: Any,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
) -> StagePayload:
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs=inputs, params=params or {}),
        data=data or {},
    )


def _preprocess_fn(monkeypatch: pytest.MonkeyPatch):
    _patch_higgs_text_stack(monkeypatch)
    scheduler = stages.create_preprocessing_executor(
        "checkpoint",
        num_codebooks=2,
        codebook_size=12,
    )
    return scheduler._fn


@pytest.mark.parametrize(
    ("inputs", "expected_prompt"),
    [
        ("hello", [101, 5, 0, 0, 202]),
        ({"text": "hello"}, [101, 5, 0, 0, 202]),
        ({"input": "speak"}, [101, 5, 0, 0, 202]),
    ],
)
def test_higgs_preprocessing_zero_shot_input_alignment(
    monkeypatch: pytest.MonkeyPatch,
    inputs: Any,
    expected_prompt: list[int],
) -> None:
    preprocess = _preprocess_fn(monkeypatch)

    result = preprocess(_payload("req", inputs))

    assert result.data == {
        "prompt_token_ids": expected_prompt,
        "num_codebooks": 2,
        "codebook_size": 12,
        "max_new_tokens": 2048,
        "temperature": 1.0,
    }


def test_higgs_preprocessing_reference_codes_and_generation_params_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preprocess = _preprocess_fn(monkeypatch)

    result = preprocess(
        _payload(
            "req",
            {
                "text": "hello",
                "reference_text": "ref",
                "reference_codes": [[1, 2], [3, 4]],
            },
            {
                "max_new_tokens": 321,
                "temperature": 0.75,
                "top_p": 0.9,
                "top_k": 7,
                "seed": 1234,
            },
        )
    )

    assert result.data == {
        "prompt_token_ids": [101, 5, 3, 3, 202],
        "reference_codes_delayed": [[1, 1024], [3, 2], [1025, 4]],
        "num_codebooks": 2,
        "codebook_size": 12,
        "max_new_tokens": 321,
        "temperature": 0.75,
        "top_p": 0.9,
        "top_k": 7,
        "seed": 1234,
    }


def test_higgs_preprocessing_reference_audio_forms_alignment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    _patch_higgs_text_stack(monkeypatch)
    load_calls: list[Any] = []

    def fake_load_audio_to_24k(reference_audio: Any) -> tuple[np.ndarray, int]:
        load_calls.append(reference_audio)
        return np.asarray([0.1, -0.2, 0.3], dtype=np.float32), 24000

    monkeypatch.setattr(stages, "load_audio_to_24k", fake_load_audio_to_24k)
    preprocess = stages.create_preprocessing_executor(
        "checkpoint",
        num_codebooks=2,
        codebook_size=12,
    )._fn

    ref_file = tmp_path / "ref.wav"
    ref_file.write_bytes(b"file-audio")
    raw_b64 = b"base64-audio"
    raw_bytes = b"bytes-audio"
    b64 = base64.b64encode(raw_b64).decode()

    path_result = preprocess(
        _payload(
            "path",
            {
                "text": "hello",
                "references": [{"audio_path": str(ref_file), "text": "speaker"}],
            },
        )
    )
    b64_result = preprocess(
        _payload(
            "b64",
            {
                "text": "hello",
                "references": [{"base64": b64, "media_type": "audio/wav"}],
            },
        )
    )
    bytes_result = preprocess(
        _payload("bytes", {"text": "hello", "reference_audio": {"bytes": raw_bytes}})
    )
    direct_bytes_result = preprocess(
        _payload("direct", {"text": "hello", "reference_audio": raw_bytes})
    )

    path_state = HiggsTtsState.from_dict(path_result.data)
    assert path_state.prompt_token_ids == []
    assert path_state.target_text == "hello"
    assert path_state.reference_text == "speaker"
    assert path_state.reference_cache_key is not None
    assert path_state.reference_cache_key.startswith("file:")
    assert torch.equal(
        path_state.reference_waveform,
        torch.tensor([[[0.1, -0.2, 0.3]]], dtype=torch.float32),
    )

    b64_state = HiggsTtsState.from_dict(b64_result.data)
    bytes_state = HiggsTtsState.from_dict(bytes_result.data)
    assert b64_state.reference_cache_key is not None
    assert b64_state.reference_cache_key.startswith("media:")
    assert bytes_state.reference_cache_key is not None
    assert bytes_state.reference_cache_key.startswith("media:")
    assert b64_state.reference_cache_key != bytes_state.reference_cache_key

    direct_bytes_state = HiggsTtsState.from_dict(direct_bytes_result.data)
    assert direct_bytes_state.reference_waveform is not None
    assert direct_bytes_state.reference_cache_key is None

    assert load_calls == [
        str(ref_file),
        {"base64": b64, "media_type": "audio/wav"},
        {"bytes": raw_bytes},
        raw_bytes,
    ]


def test_higgs_preprocessing_invalid_inputs_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preprocess = _preprocess_fn(monkeypatch)

    with pytest.raises(ValueError, match=r"reference_codes must have shape"):
        preprocess(
            _payload(
                "bad-shape",
                {"text": "hello", "reference_codes": [[1, 2, 3]]},
            )
        )

    with pytest.raises(ValueError, match=r"reference_codes is too long"):
        preprocess(
            _payload(
                "too-long",
                {
                    "text": "hello",
                    "reference_codes": [[1, 2] for _ in range(901)],
                },
            )
        )


def test_higgs_preprocessing_rejects_overlong_reference_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_higgs_text_stack(monkeypatch)
    monkeypatch.setattr(
        stages,
        "load_audio_to_24k",
        lambda _reference_audio: (
            np.zeros(12 * 24000 + 1, dtype=np.float32),
            24000,
        ),
    )
    preprocess = stages.create_preprocessing_executor(
        "checkpoint",
        num_codebooks=2,
        codebook_size=12,
    )._fn

    with pytest.raises(ValueError, match=r"reference_audio is too long"):
        preprocess(_payload("too-long-audio", {"text": "hello", "reference_audio": "x"}))


class _FakeEncoderCodec:
    SAMPLE_RATE = 24000

    def __init__(self) -> None:
        self.calls = 0
        self.model = SimpleNamespace(acoustic_encoder=torch.nn.Identity())

    def encode_reference(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        self.calls += 1
        assert sample_rate == 24000
        if waveform.ndim == 1:
            return torch.zeros((1, 2), dtype=torch.long)
        assert waveform.shape == (1, 1, 3)
        return torch.tensor([[5, 6], [7, 8]], dtype=torch.long)


def test_higgs_audio_encoder_alignment_and_cache_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_higgs_text_stack(monkeypatch)
    monkeypatch.setattr(stages.torch, "compile", lambda module, **_kwargs: module)
    codec = _FakeEncoderCodec()
    monkeypatch.setattr(stages, "get_or_load_codec", lambda *_args, **_kwargs: codec)

    encode = stages.create_audio_encoder_executor(
        "checkpoint",
        device="cpu",
        dtype="float32",
        num_codebooks=2,
    )._fn
    codec.calls = 0

    unchanged_state = HiggsTtsState(
        prompt_token_ids=[9, 8],
        reference_codes_delayed=[[1, 1024]],
        num_codebooks=2,
    )
    unchanged_payload = _payload(
        "no-op",
        {},
        data=unchanged_state.to_dict(),
    )
    assert encode(unchanged_payload).data == unchanged_state.to_dict()

    def make_raw_payload(request_id: str) -> StagePayload:
        state = HiggsTtsState(
            reference_waveform=torch.tensor([[[0.1, -0.2, 0.3]]]),
            reference_cache_key="media:stable",
            target_text="hello",
            reference_text="speaker",
            num_codebooks=2,
        )
        return _payload(request_id, {}, data=state.to_dict())

    first = encode(make_raw_payload("first"))
    second = encode(make_raw_payload("second"))

    assert codec.calls == 1
    assert first.data["reference_codes_delayed"] == [[5, 1024], [7, 6], [1025, 8]]
    assert second.data["reference_codes_delayed"] == first.data[
        "reference_codes_delayed"
    ]
    assert first.data["prompt_token_ids"] == [101, 5, 3, 7, 202]
    for key in (
        "reference_waveform",
        "reference_cache_key",
        "target_text",
        "reference_text",
    ):
        assert key not in first.data
        assert key not in second.data


def _expected_ref_fingerprint(codes: list[list[int]]) -> str:
    buf = bytearray()
    for row in codes:
        for value in row:
            buf.extend((value & 0xFF, (value >> 8) & 0xFF))
    return hashlib.blake2b(bytes(buf), digest_size=16).hexdigest()


def test_higgs_request_builder_alignment() -> None:
    reference_codes = [[1, 1024], [3, 2], [1025, 4]]
    state = HiggsTtsState(
        prompt_token_ids=[11, 12, 13],
        reference_codes_delayed=reference_codes,
        num_codebooks=2,
        codebook_size=12,
        max_new_tokens=77,
        temperature=0.55,
        top_p=0.91,
        top_k=6,
        seed=333,
    )

    data = request_builders.build_sglang_higgs_request(state, request_id="req")

    assert data.input_ids.tolist() == [11, 12, 13]
    assert data.req.rid == "req"
    assert data.req.origin_input_ids == [11, 12, 13]
    assert data.req.vocab_size == 151_936
    assert data.req.extra_key == _expected_ref_fingerprint(reference_codes)
    assert data.req._codec_suppress_tokens is None
    assert data.req._input_embeds_are_projected is False
    assert data.req.sampling_params.max_new_tokens == 77
    assert data.req.sampling_params.temperature == 0.55
    assert data.req.sampling_params.top_p == 0.91
    assert data.req.sampling_params.top_k == 6
    assert data.req.sampling_params.sampling_seed == 333
    assert data.max_new_tokens == 77
    assert data.top_p == 0.91
    assert data.top_k == 6


def test_higgs_scheduler_adapter_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([10.0, 13.25])
    monkeypatch.setattr(request_builders.time, "perf_counter", lambda: next(ticks))
    reset_calls: list[str] = []
    request_builder, result_adapter = request_builders.make_higgs_scheduler_adapters(
        SimpleNamespace(reset_request=reset_calls.append),
        max_new_tokens_cap=5,
    )
    payload = _payload(
        "req",
        {},
        params={"stream": True},
        data=HiggsTtsState(
            prompt_token_ids=[1, 2, 3],
            max_new_tokens=9,
            num_codebooks=2,
            codebook_size=12,
        ).to_dict(),
    )

    data = request_builder(payload)
    data.output_codes.append(torch.tensor([4, 5], dtype=torch.long))
    data.output_codes.append(torch.tensor([6, 7], dtype=torch.long))
    result = result_adapter(data)

    assert data.max_new_tokens == 5
    assert data.req.sampling_params.max_new_tokens == 5
    assert data.stream_metadata == {
        "modality": "audio_codes",
        "stream": True,
        "num_codebooks": 2,
        "codebook_size": 12,
    }
    assert result.data["output_codes_delayed"] == [[4, 5], [6, 7]]
    assert result.data["prompt_tokens"] == 3
    assert result.data["completion_tokens"] == 2
    assert result.data["engine_time_s"] == 3.25
    assert reset_calls == ["req"]


class _FakeVocoderCodec:
    def __init__(self, samples_per_frame: int = 4) -> None:
        self.samples_per_frame = samples_per_frame
        self.model = SimpleNamespace(
            config=SimpleNamespace(hop_length=samples_per_frame)
        )
        self.decode_inputs: list[torch.Tensor] = []
        self.decode_batch_inputs: list[list[torch.Tensor]] = []

    def decode(self, codes_TN: torch.Tensor) -> torch.Tensor:
        self.decode_inputs.append(codes_TN.detach().clone())
        frames = int(codes_TN.shape[0])
        return torch.arange(frames * self.samples_per_frame, dtype=torch.float32)

    def decode_batch(self, codes_list: list[torch.Tensor]) -> list[torch.Tensor]:
        self.decode_batch_inputs.append([codes.detach().clone() for codes in codes_list])
        return [self.decode(codes) for codes in codes_list]


def _audio_array(payload_data: dict[str, Any]) -> np.ndarray:
    assert "audio_data" not in payload_data
    assert payload_data["audio_waveform_dtype"] == "float32"
    audio = np.frombuffer(payload_data["audio_waveform"], dtype=np.float32)
    assert audio.shape == tuple(payload_data["audio_waveform_shape"])
    return audio


def test_higgs_vocoder_non_streaming_payload_alignment() -> None:
    codec = _FakeVocoderCodec()
    scheduler = HiggsStreamingVocoderScheduler(codec)
    delayed = apply_delay_pattern(torch.tensor([[1, 2], [3, 4]], dtype=torch.long))
    valid = _payload(
        "valid",
        {},
        data=HiggsTtsState(
            output_codes_delayed=delayed.tolist(),
            prompt_tokens=3,
            completion_tokens=len(delayed),
            engine_time_s=0.1234567,
            num_codebooks=2,
            codebook_size=12,
        ).to_dict(),
    )
    empty = _payload(
        "empty",
        {},
        data=HiggsTtsState(prompt_tokens=1, num_codebooks=2, codebook_size=12).to_dict(),
    )

    valid_result, empty_result = scheduler._batch_fn([valid, empty])

    assert _audio_array(valid_result.data).size > 0
    assert valid_result.data["sample_rate"] == 24000
    assert valid_result.data["modality"] == "audio"
    assert valid_result.data["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": len(delayed),
        "total_tokens": 3 + len(delayed),
        "engine_time_s": 0.123457,
    }
    assert _audio_array(empty_result.data).shape == (0,)
    assert empty_result.data["usage"] == {
        "prompt_tokens": 1,
        "completion_tokens": 0,
        "total_tokens": 1,
    }


def _stream_payload(request_id: str, delayed_rows: list[list[int]]) -> StagePayload:
    return _payload(
        request_id,
        {},
        params={"stream": True},
        data=HiggsTtsState(
            output_codes_delayed=delayed_rows,
            prompt_tokens=2,
            completion_tokens=len(delayed_rows),
            num_codebooks=2,
            codebook_size=12,
        ).to_dict(),
    )


def _stream_item(row: torch.Tensor, chunk_id: int) -> StreamItem:
    return StreamItem(
        chunk_id=chunk_id,
        data=row,
        from_stage="tts_engine",
        metadata={
            "modality": "audio_codes",
            "stream": True,
            "num_codebooks": 2,
            "codebook_size": 12,
        },
    )


def _drain_messages(scheduler: HiggsStreamingVocoderScheduler) -> list[Any]:
    messages = []
    while True:
        try:
            messages.append(scheduler.outbox.get_nowait())
        except queue.Empty:
            return messages


def test_higgs_vocoder_streaming_payload_alignment_and_cleanup() -> None:
    raw_codes = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long)
    delayed = apply_delay_pattern(raw_codes)
    codec = _FakeVocoderCodec()
    scheduler = HiggsStreamingVocoderScheduler(
        codec,
        stream_stride=3,
        stream_followup_stride=2,
        stream_holdback_tokens=0,
    )

    scheduler._on_streaming_new_request("req", _stream_payload("req", delayed.tolist()))
    for idx, row in enumerate(delayed):
        scheduler._on_chunk("req", _stream_item(row, idx))
    scheduler._on_done("req")

    messages = _drain_messages(scheduler)
    stream_messages = [msg for msg in messages if msg.type == "stream"]
    result_messages = [msg for msg in messages if msg.type == "result"]

    assert stream_messages
    assert _audio_array(stream_messages[0].data).size > 0
    assert stream_messages[0].data["sample_rate"] == 24000
    assert stream_messages[0].data["modality"] == "audio"
    assert len(result_messages) == 1
    assert result_messages[0].data.data == {
        "modality": "audio",
        "sample_rate": 24000,
        "usage": {
            "prompt_tokens": 2,
            "completion_tokens": len(delayed),
            "total_tokens": 2 + len(delayed),
        },
    }
    assert "req" not in scheduler._stream_states
    assert "req" not in scheduler._stream_payloads
    assert "req" not in scheduler._pending_done

    full_decode = _FakeVocoderCodec().decode(raw_codes)
    streaming_decode = torch.cat(
        [
            torch.from_numpy(_audio_array(message.data))
            for message in stream_messages
            if _audio_array(message.data).size
        ]
    )
    assert torch.equal(streaming_decode, full_decode)
