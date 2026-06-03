#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-off Higgs TTS entry-point alignment harness.

Compares the pre-refactor implementation at HEAD with the current worktree by
running identical mocked TTS interface calls through the public Higgs stage
factories and scheduler adapters.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any


PROBE = r"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import sys
import types
from pathlib import Path
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np


class Tensor:
    def __init__(self, data: Any, dtype: str | None = None) -> None:
        array = data.data.copy() if isinstance(data, Tensor) else np.asarray(data)
        if dtype in ("long", "int64"):
            array = array.astype(np.int64)
        elif dtype in ("int32",):
            array = array.astype(np.int32)
        elif dtype in ("float32", "float"):
            array = array.astype(np.float32)
        self.data = array
        self.dtype = dtype or str(array.dtype)
        self.device = "cpu"

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def numel(self) -> int:
        return int(self.data.size)

    def element_size(self) -> int:
        return int(self.data.itemsize)

    def to(self, *args: Any, **kwargs: Any) -> "Tensor":
        dtype = kwargs.get("dtype")
        if args:
            for arg in args:
                if arg in ("long", "int64", "int32", "float32", "float"):
                    dtype = arg
        return Tensor(self, dtype=dtype)

    def detach(self) -> "Tensor":
        return Tensor(self)

    def cpu(self) -> "Tensor":
        return Tensor(self)

    def clone(self) -> "Tensor":
        return Tensor(self)

    def contiguous(self) -> "Tensor":
        return self

    def float(self) -> "Tensor":
        return Tensor(self, dtype="float32")

    def view(self, *shape: int) -> "Tensor":
        return Tensor(self.data.reshape(shape), dtype=self.dtype)

    def reshape(self, *shape: int) -> "Tensor":
        return Tensor(self.data.reshape(shape), dtype=self.dtype)

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def tolist(self) -> list[Any]:
        return self.data.tolist()

    def item(self) -> Any:
        return self.data.item()

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self):
        for item in self.data:
            yield Tensor(item, dtype=self.dtype)

    def __getitem__(self, key: Any) -> "Tensor":
        if isinstance(key, tuple):
            key = tuple(item.data if isinstance(item, Tensor) else item for item in key)
        elif isinstance(key, Tensor):
            key = key.data
        return Tensor(self.data[key], dtype=self.dtype)

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, tuple):
            key = tuple(item.data if isinstance(item, Tensor) else item for item in key)
        elif isinstance(key, Tensor):
            key = key.data
        self.data[key] = value.data if isinstance(value, Tensor) else value

    def __ge__(self, other: Any) -> "Tensor":
        return Tensor(self.data >= (other.data if isinstance(other, Tensor) else other))

    def __lt__(self, other: Any) -> "Tensor":
        return Tensor(self.data < (other.data if isinstance(other, Tensor) else other))

    def __repr__(self) -> str:
        return f"Tensor({self.data!r})"


def install_dependency_stubs() -> None:
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = Tensor
    torch_mod.long = "long"
    torch_mod.int32 = "int32"
    torch_mod.float32 = "float32"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.device = lambda value: value
    torch_mod.tensor = lambda data, dtype=None, **_kwargs: Tensor(data, dtype=dtype)
    torch_mod.from_numpy = lambda data: Tensor(data)
    torch_mod.zeros = lambda shape, **kwargs: Tensor(np.zeros(shape), dtype=kwargs.get("dtype"))
    torch_mod.zeros_like = lambda value: Tensor(np.zeros_like(value.data), dtype=value.dtype)
    torch_mod.empty = lambda shape, **kwargs: Tensor(np.empty(shape), dtype=kwargs.get("dtype"))
    torch_mod.full = lambda shape, fill_value, **kwargs: Tensor(
        np.full(shape, fill_value), dtype=kwargs.get("dtype")
    )
    torch_mod.arange = lambda *args, **_kwargs: Tensor(np.arange(*args), dtype="long")
    torch_mod.stack = lambda values, dim=0: Tensor(
        np.stack([value.data if isinstance(value, Tensor) else value for value in values], axis=dim)
    )
    torch_mod.where = lambda cond, a, b: Tensor(
        np.where(
            cond.data if isinstance(cond, Tensor) else cond,
            a.data if isinstance(a, Tensor) else a,
            b.data if isinstance(b, Tensor) else b,
        )
    )
    torch_mod.compile = lambda module, **_kwargs: module
    torch_nn = types.ModuleType("torch.nn")

    class Identity:
        def __call__(self, value: Any) -> Any:
            return value

    torch_nn.Identity = Identity
    torch_nn.Module = object
    torch_mod.nn = torch_nn
    sys.modules["torch"] = torch_mod
    sys.modules["torch.nn"] = torch_nn

    torchaudio_mod = types.ModuleType("torchaudio")
    torchaudio_functional = types.ModuleType("torchaudio.functional")
    torchaudio_functional.resample = lambda wav, _src, _dst: wav
    torchaudio_mod.functional = torchaudio_functional
    sys.modules["torchaudio"] = torchaudio_mod
    sys.modules["torchaudio.functional"] = torchaudio_functional

    tokenizers_mod = types.ModuleType("tokenizers")

    class Tokenizer:
        @staticmethod
        def from_file(_path: str) -> object:
            return object()

    tokenizers_mod.Tokenizer = Tokenizer
    sys.modules["tokenizers"] = tokenizers_mod

    transformers_mod = types.ModuleType("transformers")
    class PretrainedConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class AutoConfig:
        registry: dict[str, Any] = {}

        @classmethod
        def register(cls, name: str, config_cls: Any) -> None:
            cls.registry[name] = config_cls

    transformers_mod.PretrainedConfig = PretrainedConfig
    transformers_mod.CONFIG_MAPPING = {"qwen3": PretrainedConfig}
    transformers_mod.AutoConfig = AutoConfig
    transformers_mod.PreTrainedTokenizerFast = lambda *args, **kwargs: object()
    sys.modules["transformers"] = transformers_mod

    hf_mod = types.ModuleType("huggingface_hub")
    hf_mod.snapshot_download = lambda checkpoint: checkpoint
    sys.modules["huggingface_hub"] = hf_mod

    audio_codec_mod = types.ModuleType("sglang_omni.models.higgs_tts.audio_codec")

    class HiggsAudioCodec:
        SAMPLE_RATE = 24000

        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> "HiggsAudioCodec":
            return cls()

    audio_codec_mod.HiggsAudioCodec = HiggsAudioCodec
    sys.modules["sglang_omni.models.higgs_tts.audio_codec"] = audio_codec_mod

    model_runner_mod = types.ModuleType("sglang_omni.models.higgs_tts.model_runner")
    model_runner_mod.HiggsTTSModelRunner = object
    sys.modules["sglang_omni.models.higgs_tts.model_runner"] = model_runner_mod

    prep_pkg_mod = types.ModuleType("sglang_omni.preprocessing")
    prep_pkg_mod.__path__ = []
    sys.modules["sglang_omni.preprocessing"] = prep_pkg_mod

    cache_key_mod = types.ModuleType("sglang_omni.preprocessing.cache_key")
    cache_key_mod.hash_bytes = lambda data: hashlib.blake2b(bytes(data), digest_size=16).hexdigest()
    cache_key_mod.hash_media_item = cache_key_mod.hash_bytes
    sys.modules["sglang_omni.preprocessing.cache_key"] = cache_key_mod

    prep_audio_mod = types.ModuleType("sglang_omni.preprocessing.audio")

    class AudioMediaIO:
        def __init__(self, target_sr: int) -> None:
            self.target_sr = target_sr

        def load_bytes(self, _data: bytes) -> tuple[np.ndarray, int]:
            return np.asarray([0.0], dtype=np.float32), self.target_sr

        def load_file(self, _path: Path) -> tuple[np.ndarray, int]:
            return np.asarray([0.0], dtype=np.float32), self.target_sr

        def load_base64(self, _media_type: str, _data: str) -> tuple[np.ndarray, int]:
            return np.asarray([0.0], dtype=np.float32), self.target_sr

    prep_audio_mod.AudioMediaIO = AudioMediaIO
    sys.modules["sglang_omni.preprocessing.audio"] = prep_audio_mod

    prep_base_mod = types.ModuleType("sglang_omni.preprocessing.base")
    prep_base_mod._is_url = lambda value: isinstance(value, str) and value.startswith(("http://", "https://"))
    sys.modules["sglang_omni.preprocessing.base"] = prep_base_mod

    prep_connector_mod = types.ModuleType("sglang_omni.preprocessing.resource_connector")
    prep_connector_mod.global_http_connection = SimpleNamespace(get_sync_client=lambda: None)
    sys.modules["sglang_omni.preprocessing.resource_connector"] = prep_connector_mod

    sglang_backend_mod = types.ModuleType("sglang_omni.scheduling.sglang_backend")

    @dataclass
    class SGLangARRequestData:
        input_ids: Any
        req: Any
        max_new_tokens: int = 0
        temperature: float = 1.0
        top_p: float = 1.0
        top_k: int = -1
        stage_payload: Any | None = None

    sglang_backend_mod.SGLangARRequestData = SGLangARRequestData
    sglang_backend_mod.SGLangOutputProcessor = object
    sglang_backend_mod.build_sglang_server_args = lambda *args, **kwargs: SimpleNamespace()
    sys.modules["sglang_omni.scheduling.sglang_backend"] = sglang_backend_mod

    bootstrap_mod = types.ModuleType("sglang_omni.scheduling.bootstrap")
    bootstrap_mod.create_sglang_infrastructure = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("not used by alignment probe")
    )
    sys.modules["sglang_omni.scheduling.bootstrap"] = bootstrap_mod

    omni_scheduler_mod = types.ModuleType("sglang_omni.scheduling.omni_scheduler")
    omni_scheduler_mod.OmniScheduler = object
    sys.modules["sglang_omni.scheduling.omni_scheduler"] = omni_scheduler_mod

    schedule_batch_mod = types.ModuleType("sglang.srt.managers.schedule_batch")

    class Req:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class SamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)
            self.top_p = kwargs.get("top_p", 1.0)
            self.top_k = kwargs.get("top_k", -1)
            self.sampling_seed = kwargs.get("sampling_seed", kwargs.get("seed", None))

        def normalize(self, tokenizer: Any = None) -> None:
            del tokenizer
            self.stop_strs = []
            self.stop_regex_strs = []

    schedule_batch_mod.Req = Req
    sampling_params_mod = types.ModuleType("sglang.srt.sampling.sampling_params")
    sampling_params_mod.SamplingParams = SamplingParams
    sys.modules["sglang"] = types.ModuleType("sglang")
    sys.modules["sglang.srt"] = types.ModuleType("sglang.srt")
    sys.modules["sglang.srt.managers"] = types.ModuleType("sglang.srt.managers")
    sys.modules["sglang.srt.managers.schedule_batch"] = schedule_batch_mod
    sys.modules["sglang.srt.sampling"] = types.ModuleType("sglang.srt.sampling")
    sys.modules["sglang.srt.sampling.sampling_params"] = sampling_params_mod


install_dependency_stubs()
import torch

from sglang_omni.models.higgs_tts import request_builders, stages
from sglang_omni.models.higgs_tts.payload_types import HiggsTtsState
from sglang_omni.models.higgs_tts.utils import apply_delay_pattern
from sglang_omni.models.higgs_tts.vocoder_scheduler import (
    HiggsStreamingVocoderScheduler,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto import OmniRequest, StagePayload


class TraceAdapter:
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


class FakeEncoderCodec:
    SAMPLE_RATE = 24000

    def __init__(self) -> None:
        self.calls = 0
        self.model = SimpleNamespace(acoustic_encoder=torch.nn.Identity())

    def encode_reference(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        self.calls += 1
        if waveform.ndim == 1:
            return torch.zeros((1, 2), dtype=torch.long)
        return torch.tensor([[5, 6], [7, 8]], dtype=torch.long)


class FakeVocoderCodec:
    def __init__(self, samples_per_frame: int = 4) -> None:
        self.samples_per_frame = samples_per_frame
        self.model = SimpleNamespace(
            config=SimpleNamespace(hop_length=samples_per_frame)
        )

    def decode(self, codes_TN: torch.Tensor) -> torch.Tensor:
        frames = int(codes_TN.shape[0])
        return torch.arange(frames * self.samples_per_frame, dtype=torch.float32)

    def decode_batch(self, codes_list: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.decode(codes) for codes in codes_list]


def payload(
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


def canonical(obj: Any) -> Any:
    if isinstance(obj, StagePayload):
        return {
            "request_id": obj.request_id,
            "inputs": canonical(obj.request.inputs),
            "params": canonical(obj.request.params),
            "data": canonical(obj.data),
        }
    if isinstance(obj, torch.Tensor):
        return {
            "__tensor__": True,
            "dtype": str(obj.dtype),
            "shape": list(obj.shape),
            "values": obj.detach().cpu().tolist(),
        }
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray__": True,
            "dtype": str(obj.dtype),
            "shape": list(obj.shape),
            "values": obj.tolist(),
        }
    if isinstance(obj, bytes):
        return {"__bytes__": base64.b64encode(obj).decode()}
    if isinstance(obj, dict):
        return {str(key): canonical(value) for key, value in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [canonical(value) for value in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def digest(obj: Any) -> str:
    raw = json.dumps(canonical(obj), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.blake2b(raw, digest_size=12).hexdigest()


def make_capture(trace: list[dict[str, Any]], name: str, inp: Any, out: Any) -> None:
    trace.append(
        {
            "name": name,
            "input_digest": digest(inp),
            "output_digest": digest(out),
            "input": canonical(inp),
            "output": canonical(out),
        }
    )


def patch_stages() -> FakeEncoderCodec:
    stages.resolve_checkpoint = lambda model_path: model_path
    stages.Tokenizer.from_file = lambda _path: object()
    stages.PreTrainedTokenizerFast = lambda tokenizer_object: object()
    stages.HiggsTokenizerAdapter = TraceAdapter
    stages.torch.compile = lambda module, **_kwargs: module

    def fake_load_audio_to_24k(reference_audio: Any) -> tuple[np.ndarray, int]:
        return np.asarray([0.1, -0.2, 0.3], dtype=np.float32), 24000

    stages.load_audio_to_24k = fake_load_audio_to_24k
    codec = FakeEncoderCodec()
    stages.get_or_load_codec = lambda *_args, **_kwargs: codec
    return codec


def run_probe() -> dict[str, Any]:
    trace: list[dict[str, Any]] = []
    codec = patch_stages()

    preprocess = stages.create_preprocessing_executor(
        "checkpoint",
        num_codebooks=2,
        codebook_size=12,
    )._fn

    cases = [
        payload("zero-string", "hello"),
        payload("zero-input", {"input": "speak"}),
        payload(
            "codes",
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
        ),
        payload(
            "audio",
            {
                "text": "hello",
                "references": [{"base64": base64.b64encode(b"audio").decode(), "text": "speaker"}],
            },
        ),
    ]

    preprocessed: dict[str, StagePayload] = {}
    for case in cases:
        before = canonical(case)
        result = preprocess(case)
        preprocessed[result.request_id] = result
        make_capture(trace, f"preprocess:{result.request_id}", before, result)

    encode = stages.create_audio_encoder_executor(
        "checkpoint",
        device="cpu",
        dtype="float32",
        num_codebooks=2,
    )._fn
    encoded_audio = encode(preprocessed["audio"])
    make_capture(trace, "audio_encoder:audio", preprocessed["audio"], encoded_audio)
    make_capture(trace, "audio_encoder_codec_calls", {}, {"calls": codec.calls})

    ticks = iter([10.0, 13.25])
    request_builders.time.perf_counter = lambda: next(ticks)
    reset_calls: list[str] = []
    request_builder, result_adapter = request_builders.make_higgs_scheduler_adapters(
        SimpleNamespace(reset_request=reset_calls.append),
        max_new_tokens_cap=5,
    )
    engine_payload = payload(
        "engine",
        {},
        params={"stream": True},
        data=HiggsTtsState(
            prompt_token_ids=[1, 2, 3],
            reference_codes_delayed=[[1, 1024], [3, 2], [1025, 4]],
            max_new_tokens=9,
            num_codebooks=2,
            codebook_size=12,
        ).to_dict(),
    )
    request_data = request_builder(engine_payload)
    request_data.output_codes.append(torch.tensor([4, 5], dtype=torch.long))
    request_data.output_codes.append(torch.tensor([6, 7], dtype=torch.long))
    make_capture(
        trace,
        "tts_engine_request_builder",
        engine_payload,
        {
            "input_ids": request_data.input_ids,
            "origin_input_ids": request_data.req.origin_input_ids,
            "rid": request_data.req.rid,
            "vocab_size": request_data.req.vocab_size,
            "extra_key": request_data.req.extra_key,
            "max_new_tokens": request_data.max_new_tokens,
            "sampling_max_new_tokens": request_data.req.sampling_params.max_new_tokens,
            "stream_metadata": request_data.stream_metadata,
        },
    )
    engine_result = result_adapter(request_data)
    make_capture(
        trace,
        "tts_engine_result_adapter",
        {"output_codes": request_data.output_codes, "reset_calls": reset_calls},
        engine_result,
    )

    vocoder = HiggsStreamingVocoderScheduler(FakeVocoderCodec())
    delayed = apply_delay_pattern(torch.tensor([[1, 2], [3, 4]], dtype=torch.long))
    vocoder_payload = payload(
        "vocoder",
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
    vocoder_result, = vocoder._batch_fn([vocoder_payload])
    make_capture(trace, "vocoder_batch", vocoder_payload, vocoder_result)

    stream_vocoder = HiggsStreamingVocoderScheduler(
        FakeVocoderCodec(),
        stream_stride=3,
        stream_followup_stride=2,
        stream_holdback_tokens=0,
    )
    stream_payload = payload(
        "stream",
        {},
        params={"stream": True},
        data=HiggsTtsState(
            output_codes_delayed=delayed.tolist(),
            prompt_tokens=2,
            completion_tokens=len(delayed),
            num_codebooks=2,
            codebook_size=12,
        ).to_dict(),
    )
    stream_vocoder._on_streaming_new_request("stream", stream_payload)
    for idx, row in enumerate(delayed):
        stream_vocoder._on_chunk(
            "stream",
            StreamItem(
                chunk_id=idx,
                data=row,
                from_stage="tts_engine",
                metadata={
                    "modality": "audio_codes",
                    "stream": True,
                    "num_codebooks": 2,
                    "codebook_size": 12,
                },
            ),
        )
    stream_vocoder._on_done("stream")
    stream_messages = []
    while True:
        try:
            msg = stream_vocoder.outbox.get_nowait()
        except queue.Empty:
            break
        stream_messages.append(canonical(msg))
    make_capture(trace, "vocoder_stream", stream_payload, stream_messages)

    return {
        "repo": os.getcwd(),
        "trace_count": len(trace),
        "trace": trace,
    }


print(json.dumps(run_probe(), sort_keys=True))
"""


def run_probe(repo: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo)
    proc = subprocess.run(
        [sys.executable, "-c", PROBE],
        cwd=repo,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"probe failed in {repo}\nstdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def export_head(repo: Path, destination: Path) -> None:
    proc = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "failed to export HEAD with git archive\n"
            f"stderr:\n{proc.stderr.decode(errors='replace')}"
    )
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=__import__("io").BytesIO(proc.stdout), mode="r:") as tar:
        tar.extractall(destination, filter="data")


def summarize(report: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for item in report["trace"]:
        rows.append(
            {
                "name": item["name"],
                "input_digest": item["input_digest"],
                "output_digest": item["output_digest"],
            }
        )
    return rows


def compare(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    baseline_by_name = {item["name"]: item for item in baseline["trace"]}
    current_by_name = {item["name"]: item for item in current["trace"]}
    if baseline_by_name.keys() != current_by_name.keys():
        diffs.append(
            f"trace names differ: baseline={sorted(baseline_by_name)} "
            f"current={sorted(current_by_name)}"
        )
        return diffs
    for name in sorted(baseline_by_name):
        before = baseline_by_name[name]
        after = current_by_name[name]
        if before["input"] != after["input"]:
            diffs.append(f"{name}: input differs")
        if before["output"] != after["output"]:
            diffs.append(f"{name}: output differs")
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep-baseline",
        action="store_true",
        help="Keep the temporary HEAD worktree for manual inspection.",
    )
    args = parser.parse_args()

    repo = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="higgs-tts-baseline-") as tmp:
        baseline_repo = Path(tmp) / "repo"
        export_head(repo, baseline_repo)
        try:
            baseline = run_probe(baseline_repo)
            current = run_probe(repo)
            diffs = compare(baseline, current)
            result = {
                "baseline_repo": str(baseline_repo),
                "current_repo": str(repo),
                "baseline": summarize(baseline),
                "current": summarize(current),
                "aligned": not diffs,
                "diffs": diffs,
            }
            print(json.dumps(result, indent=2, sort_keys=True))
            if args.keep_baseline:
                print(f"kept baseline worktree: {baseline_repo}", file=sys.stderr)
            return 1 if diffs else 0
        finally:
            if args.keep_baseline:
                # Prevent TemporaryDirectory cleanup from deleting it.
                persistent = Path(tempfile.mkdtemp(prefix="higgs-tts-baseline-kept-"))
                shutil.move(str(baseline_repo), str(persistent / "repo"))


if __name__ == "__main__":
    raise SystemExit(main())
