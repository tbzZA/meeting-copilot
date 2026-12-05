"""Whisper quality settings and CUDA fallback. The model itself is a fake."""

import builtins
import logging
import os
from pathlib import Path

import numpy as np
import pytest

import meeting_copilot.stt as stt_module
from meeting_copilot.config import config_from_dict
from meeting_copilot.stt import (
    DEFAULT_TEMPERATURES,
    FasterWhisperTranscriber,
    build_initial_prompt,
    prepare_windows_cuda_dlls,
    select_whisper_runtime,
)


class Segment:
    def __init__(self, text: str) -> None:
        self.text = text


class GoodModel:
    def __init__(self) -> None:
        self.kwargs = None
        self.audio = None

    def transcribe(self, audio, **kwargs):
        self.audio = audio
        self.kwargs = kwargs
        return [Segment(" Can we ship the pilot?")], None


def _pcm() -> bytes:
    return (np.array([1000, -1000, 800, -800], dtype="<i2")).tobytes()


def test_cpu_default_ignores_a_visible_gpu():
    runtime = select_whisper_runtime(
        "small.en",
        "small.en",
        device="cpu",
        probe=lambda: True,
        cpu_compute_type="int8",
    )
    assert (runtime.model_size, runtime.device, runtime.compute_type) == ("small.en", "cpu", "int8")
    assert runtime.allow_cpu_fallback is False


def test_auto_uses_cuda_and_arms_fallback_only_when_a_device_is_visible():
    visible = select_whisper_runtime("small.en", "small.en", device="auto", probe=lambda: True)
    assert visible.device == "cuda"
    assert visible.allow_cpu_fallback is True
    assert visible.compute_type == "float16"
    hidden = select_whisper_runtime("small.en", "small.en", device="auto", probe=lambda: False)
    assert hidden.device == "cpu"
    assert hidden.allow_cpu_fallback is False


def test_forced_cuda_does_not_fall_back(caplog):
    def boom():
        raise RuntimeError("cublas64_12.dll is not found")

    stt = FasterWhisperTranscriber(
        "small.en",
        "cuda",
        "float16",
        "en",
        model_factory=boom,
        allow_cpu_fallback=False,
        cpu_model_size="small.en",
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="cublas"):
            stt.transcribe_pcm(_pcm(), 16000)
    assert stt.active_device == "cuda"
    assert "Falling back" not in caplog.text


def test_cuda_load_failure_falls_back_to_the_cpu_model(caplog):
    cpu = GoodModel()

    def boom():
        raise RuntimeError("Could not load library libcudnn.so")

    stt = FasterWhisperTranscriber(
        "small.en",
        "cuda",
        "float16",
        "en",
        model_factory=boom,
        fallback_factory=lambda: cpu,
        allow_cpu_fallback=True,
        cpu_model_size="small.en",
        cpu_compute_type="int8",
    )
    with caplog.at_level(logging.WARNING):
        text = stt.transcribe_pcm(_pcm(), 16000, initial_prompt="NIST")
    assert text == "Can we ship the pilot?"
    assert stt.active_device == "cpu"
    assert stt.active_model == "small.en"
    assert stt.compute_type == "int8"
    assert "CUDA model load failed" in caplog.text
    assert "cublas/cudnn" in caplog.text
    assert "Falling back to CPU model small.en" in caplog.text
    assert "CUDA_VISIBLE_DEVICES" in caplog.text
    assert cpu.kwargs["beam_size"] == 5
    assert cpu.kwargs["temperature"] == DEFAULT_TEMPERATURES
    assert cpu.kwargs["initial_prompt"] == "NIST"


def test_cuda_transcribe_failure_retries_on_cpu(caplog):
    class CudaBoom:
        def transcribe(self, audio, **kwargs):
            raise RuntimeError("cublasLt64_12.dll not found")

    cpu = GoodModel()
    stt = FasterWhisperTranscriber(
        "small.en",
        "cuda",
        "float16",
        "en",
        model_factory=lambda: CudaBoom(),
        fallback_factory=lambda: cpu,
        allow_cpu_fallback=True,
        cpu_model_size="small.en",
        cpu_compute_type="int8",
    )
    with caplog.at_level(logging.WARNING):
        text = stt.transcribe_audio(np.zeros(1600, dtype=np.float32))
    assert text == "Can we ship the pilot?"
    assert stt.active_device == "cpu"
    assert stt.active_model == "small.en"
    assert "CUDA transcribe failed" in caplog.text
    assert cpu.audio is not None
    assert cpu.audio.dtype == np.float32


def test_initial_prompt_keeps_vocabulary_and_the_recent_tail():
    vocab = ["NIST", "LLM", "cyber", "SOC"]
    recent = ["alpha " * 80, "the pilot ships Friday"]
    prompt = build_initial_prompt(recent, vocab, max_chars=120)
    assert prompt.startswith("NIST, LLM, cyber, SOC")
    assert "Friday" in prompt
    assert len(prompt) <= 120
    assert build_initial_prompt([], []) == ""


def test_from_config_selects_cpu_even_if_cuda_is_visible():
    config = config_from_dict(
        {
            "stt": {
                "device": "cpu",
                "cpu_model": "small.en",
                "cuda_model": "small.en",
                "compute_type": "int8",
                "beam_size": 5,
            }
        }
    )
    stt = FasterWhisperTranscriber.from_config(config, probe=lambda: True)
    assert stt.active_device == "cpu"
    assert stt.active_model == "small.en"
    assert stt.compute_type == "int8"
    assert stt.beam_size == 5
    assert stt.allow_cpu_fallback is False


def _norm(path: Path | str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _make_bins(root: Path, *, cublas: bool = True, cudnn: bool = True) -> tuple[Path, Path]:
    cublas_bin = root / "nvidia" / "cublas" / "bin"
    cudnn_bin = root / "nvidia" / "cudnn" / "bin"
    if cublas:
        cublas_bin.mkdir(parents=True)
    if cudnn:
        cudnn_bin.mkdir(parents=True)
    return cublas_bin, cudnn_bin


def _patch_windows_dlls(monkeypatch, path: str = "/usr/bin"):
    calls: list[str] = []
    handles: list[object] = []

    def add_dll_directory(directory: str):
        calls.append(directory)
        handle = object()
        handles.append(handle)
        return handle

    monkeypatch.setattr(stt_module.platform, "system", lambda: "Windows")
    monkeypatch.setattr(stt_module.os, "add_dll_directory", add_dll_directory, raising=False)
    monkeypatch.setenv("PATH", path)
    return calls, handles


def test_windows_registers_cublas_and_cudnn_from_site_packages(monkeypatch, tmp_path):
    site_packages = tmp_path / "site-packages"
    cublas, cudnn = _make_bins(site_packages)
    calls, handles = _patch_windows_dlls(monkeypatch, path=os.pathsep.join(["/usr/bin", "/bin"]))
    monkeypatch.setattr(stt_module.site, "getsitepackages", lambda: [str(site_packages)])
    monkeypatch.setattr(stt_module.sys, "prefix", str(tmp_path / "prefix-without-nvidia"))
    before = len(stt_module._dll_handles)

    prepare_windows_cuda_dlls()

    cublas_s = os.path.abspath(cublas)
    cudnn_s = os.path.abspath(cudnn)
    assert [_norm(call) for call in calls] == [_norm(cublas_s), _norm(cudnn_s)]
    assert stt_module._dll_handles[before:] == handles
    parts = os.environ["PATH"].split(os.pathsep)
    # Each existing directory is prepended, cublas first, so cudnn stays in front.
    assert parts[:3] == [cudnn_s, cublas_s, "/usr/bin"]
    assert parts[3:] == ["/bin"]


def test_windows_sys_prefix_finds_bins_when_getsitepackages_fails(monkeypatch, tmp_path):
    prefix = tmp_path / "venv"
    cublas, cudnn = _make_bins(prefix / "Lib" / "site-packages")
    calls, _handles = _patch_windows_dlls(monkeypatch)

    def boom():
        raise AttributeError("getsitepackages")

    monkeypatch.setattr(stt_module.site, "getsitepackages", boom)
    monkeypatch.setattr(stt_module.sys, "prefix", str(prefix))

    prepare_windows_cuda_dlls()

    assert [_norm(call) for call in calls] == [_norm(cublas), _norm(cudnn)]
    assert os.environ["PATH"].split(os.pathsep)[0] == os.path.abspath(cudnn)


def test_windows_sys_prefix_lib_site_packages_is_searched(monkeypatch, tmp_path):
    prefix = tmp_path / "venv"
    cublas, _cudnn = _make_bins(prefix / "lib" / "site-packages", cudnn=False)
    calls, _handles = _patch_windows_dlls(monkeypatch)
    monkeypatch.setattr(stt_module.site, "getsitepackages", lambda: [])
    monkeypatch.setattr(stt_module.sys, "prefix", str(prefix))

    prepare_windows_cuda_dlls()

    assert [_norm(call) for call in calls] == [_norm(cublas)]
    assert os.environ["PATH"].split(os.pathsep)[0] == os.path.abspath(cublas)


def test_windows_dedupes_site_packages_and_sys_prefix(monkeypatch, tmp_path):
    prefix = tmp_path / "venv"
    site_packages = prefix / "Lib" / "site-packages"
    _make_bins(site_packages)
    calls, handles = _patch_windows_dlls(monkeypatch)
    monkeypatch.setattr(stt_module.site, "getsitepackages", lambda: [str(site_packages)])
    monkeypatch.setattr(stt_module.sys, "prefix", str(prefix))

    prepare_windows_cuda_dlls()

    assert len(calls) == 2
    assert len(handles) == 2


def test_windows_skips_missing_nvidia_bins(monkeypatch, tmp_path):
    site_packages = tmp_path / "site-packages"
    cublas, _cudnn = _make_bins(site_packages, cudnn=False)
    calls, _handles = _patch_windows_dlls(monkeypatch, path="/usr/bin")
    monkeypatch.setattr(stt_module.site, "getsitepackages", lambda: [str(site_packages)])
    monkeypatch.setattr(stt_module.sys, "prefix", str(tmp_path / "empty-prefix"))

    prepare_windows_cuda_dlls()

    assert [_norm(call) for call in calls] == [_norm(cublas)]
    assert os.environ["PATH"].split(os.pathsep) == [os.path.abspath(cublas), "/usr/bin"]


def test_windows_dll_registration_is_idempotent(monkeypatch, tmp_path):
    site_packages = tmp_path / "site-packages"
    _make_bins(site_packages)
    calls, handles = _patch_windows_dlls(monkeypatch)
    monkeypatch.setattr(stt_module.site, "getsitepackages", lambda: [str(site_packages)])
    monkeypatch.setattr(stt_module.sys, "prefix", str(tmp_path / "empty-prefix"))

    prepare_windows_cuda_dlls()
    first = os.environ["PATH"]
    prepare_windows_cuda_dlls()

    assert os.environ["PATH"] == first
    assert len(calls) == 2
    assert len(handles) == 2


def test_windows_dll_registration_is_a_noop_off_windows(monkeypatch, tmp_path):
    site_packages = tmp_path / "site-packages"
    _make_bins(site_packages)
    calls: list[str] = []
    monkeypatch.setattr(stt_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        stt_module.os,
        "add_dll_directory",
        lambda directory: calls.append(directory),
        raising=False,
    )
    monkeypatch.setattr(stt_module.site, "getsitepackages", lambda: [str(site_packages)])
    monkeypatch.setattr(stt_module.sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setenv("PATH", "/usr/bin")

    prepare_windows_cuda_dlls()

    assert calls == []
    assert os.environ["PATH"] == "/usr/bin"


def test_add_dll_directory_failure_still_prepends_path(monkeypatch, tmp_path, caplog):
    site_packages = tmp_path / "site-packages"
    cublas, cudnn = _make_bins(site_packages)
    calls: list[str] = []

    def add_dll_directory(directory: str):
        calls.append(directory)
        raise OSError("access denied")

    monkeypatch.setattr(stt_module.platform, "system", lambda: "Windows")
    monkeypatch.setattr(stt_module.os, "add_dll_directory", add_dll_directory, raising=False)
    monkeypatch.setattr(stt_module.site, "getsitepackages", lambda: [str(site_packages)])
    monkeypatch.setattr(stt_module.sys, "prefix", str(tmp_path / "empty-prefix"))
    monkeypatch.setenv("PATH", "/usr/bin")
    before = len(stt_module._dll_handles)

    with caplog.at_level(logging.WARNING):
        prepare_windows_cuda_dlls()

    assert [_norm(call) for call in calls] == [_norm(cublas), _norm(cudnn)]
    assert len(stt_module._dll_handles) == before
    assert os.environ["PATH"].split(os.pathsep)[:2] == [os.path.abspath(cudnn), os.path.abspath(cublas)]
    assert "Could not register NVIDIA CUDA DLL directory" in caplog.text
    assert "prepended to PATH" in caplog.text


def test_cuda_probe_prepares_dlls_before_importing_ctranslate2(monkeypatch):
    order: list[str] = []
    monkeypatch.setattr(stt_module, "prepare_windows_cuda_dlls", lambda: order.append("prepare"))
    real_import = builtins.__import__

    def tracking_import(name, *args, **kwargs):
        if name == "ctranslate2":
            order.append("import")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = tracking_import
    try:
        stt_module.default_cuda_probe()
    finally:
        builtins.__import__ = real_import
    assert order[0] == "prepare"
    assert "import" in order
    assert order.index("prepare") < order.index("import")


def test_build_prepares_dlls_before_importing_faster_whisper():
    order: list[str] = []
    real_prepare = stt_module.prepare_windows_cuda_dlls
    real_import = builtins.__import__

    def tracking_import(name, *args, **kwargs):
        if name == "faster_whisper":
            order.append("import")
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    stt_module.prepare_windows_cuda_dlls = lambda: order.append("prepare")
    builtins.__import__ = tracking_import
    try:
        engine = FasterWhisperTranscriber("large-v3-turbo", "cpu", "int8")
        with pytest.raises(RuntimeError, match="faster-whisper"):
            engine._build()
    finally:
        builtins.__import__ = real_import
        stt_module.prepare_windows_cuda_dlls = real_prepare
    assert order == ["prepare", "import"]


def test_empty_cuda_model_defaults_to_large_v3_turbo():
    runtime = select_whisper_runtime("", "small.en", device="cuda", probe=lambda: False)
    assert runtime.model_size == "large-v3-turbo"
    assert runtime.device == "cuda"
    assert runtime.compute_type == "float16"
    assert runtime.allow_cpu_fallback is False


def test_from_config_uses_large_v3_turbo_when_cuda_is_visible():
    config = config_from_dict({})
    stt = FasterWhisperTranscriber.from_config(config, probe=lambda: True)
    assert stt.active_device == "cuda"
    assert stt.active_model == "large-v3-turbo"
    assert stt.compute_type == "float16"
    assert stt.allow_cpu_fallback is True
    assert stt._cpu_model_size == "small.en"
