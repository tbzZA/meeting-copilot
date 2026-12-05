"""Local transcription with faster-whisper.

Utterances arrive whole (see segment.py). CUDA is used when `device` is
`cuda`, or `auto` and a device is visible. If the CUDA model cannot load or
the first transcribe fails (missing cublas/cudnn is the usual cause), `auto`
logs that and reloads the CPU model. No environment variable is required.
Nothing is sent to a cloud STT API. The model is constructed lazily so unit
tests never download weights.

On Windows, before ctranslate2 or faster-whisper is imported, DLL folders
from the nvidia-cublas-cu12 and nvidia-cudnn-cu12 wheels are registered with
os.add_dll_directory and prepended to PATH. Other platforms skip that.
"""

from __future__ import annotations

import logging
import os
import platform
import site
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from meeting_copilot.audio import to_float32_mono_16k

logger = logging.getLogger("meeting_copilot.stt")

# faster-whisper's built-in temperature fallback. The first pass is beam
# search at 0; later values are sampled only if a threshold fails.
DEFAULT_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
_PROMPT_CHARS = 224
# Empty cuda_model falls back to the same size config.toml uses by default.
DEFAULT_CUDA_MODEL = "large-v3-turbo"
_NVIDIA_DLL_RELATIVE = (
    ("nvidia", "cublas", "bin"),
    ("nvidia", "cudnn", "bin"),
)
# add_dll_directory cookies remove the directory if they are garbage-collected.
_dll_handles: list[object] = []
_registered_dll_dirs: set[str] = set()


def _site_package_roots() -> list[str]:
    """site-packages directories from site.getsitepackages and sys.prefix."""
    roots: list[str] = []
    try:
        discovered = site.getsitepackages()
    except Exception:
        discovered = []
    if isinstance(discovered, (list, tuple)):
        roots.extend(str(entry) for entry in discovered if entry)
    prefix = sys.prefix
    if prefix:
        roots.append(os.path.join(prefix, "Lib", "site-packages"))
        roots.append(os.path.join(prefix, "lib", "site-packages"))
    unique: list[str] = []
    seen: set[str] = set()
    for root in roots:
        key = os.path.normcase(os.path.abspath(root))
        if key in seen:
            continue
        seen.add(key)
        unique.append(root)
    return unique


def _nvidia_cuda_bin_dirs() -> list[str]:
    """Existing site-packages/nvidia/{cublas,cudnn}/bin directories."""
    found: list[str] = []
    seen: set[str] = set()
    for root in _site_package_roots():
        for parts in _NVIDIA_DLL_RELATIVE:
            candidate = os.path.abspath(os.path.join(root, *parts))
            key = os.path.normcase(candidate)
            if key in seen:
                continue
            seen.add(key)
            if os.path.isdir(candidate):
                found.append(candidate)
    return found


def _prepend_path(directory: str) -> None:
    current = os.environ.get("PATH", "")
    skip = os.path.normcase(directory)
    kept: list[str] = []
    for piece in current.split(os.pathsep):
        if not piece:
            continue
        if os.path.normcase(os.path.abspath(piece)) == skip:
            continue
        kept.append(piece)
    if kept:
        os.environ["PATH"] = directory + os.pathsep + os.pathsep.join(kept)
    else:
        os.environ["PATH"] = directory


def prepare_windows_cuda_dlls() -> None:
    """Register pip CUDA DLL directories before ctranslate2 loads.

    Windows only. nvidia-cublas-cu12 and nvidia-cudnn-cu12 (9.x) install
    DLLs under site-packages/nvidia/cublas/bin and
    site-packages/nvidia/cudnn/bin. Python 3.8+ does not search PATH for
    extension-module dependencies unless the directory is also passed to
    os.add_dll_directory, and ctranslate2 still LoadLibrary-searches PATH.
    Both are required. Other platforms do nothing. A failure here is logged
    and does not disable the CUDA-to-CPU fallback.
    """
    if platform.system() != "Windows":
        return
    for directory in _nvidia_cuda_bin_dirs():
        key = os.path.normcase(directory)
        if key in _registered_dll_dirs:
            continue
        try:
            handle = os.add_dll_directory(directory)
        except (OSError, AttributeError) as exc:
            logger.warning(
                "Could not register NVIDIA CUDA DLL directory %s (%s). "
                "It was still prepended to PATH.",
                directory,
                exc,
            )
        else:
            _dll_handles.append(handle)
        _prepend_path(directory)
        _registered_dll_dirs.add(key)


@dataclass(frozen=True)
class WhisperRuntime:
    model_size: str
    device: str
    compute_type: str
    allow_cpu_fallback: bool = False


def default_cuda_probe() -> bool:
    """True only when CTranslate2 can see a CUDA device. Import failure is CPU."""
    prepare_windows_cuda_dlls()
    try:
        import ctranslate2
    except Exception:
        return False
    try:
        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:
        return False


def select_whisper_runtime(
    cuda_model: str,
    cpu_model: str,
    *,
    device: str = "auto",
    probe: Callable[[], bool] | None = None,
    cpu_compute_type: str = "int8",
    cuda_compute_type: str = "float16",
) -> WhisperRuntime:
    choice = (device or "auto").strip().lower()
    if choice not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"stt device must be auto, cpu, or cuda, not {device!r}")
    cpu_compute = cpu_compute_type or "int8"
    cuda_compute = cuda_compute_type or "float16"
    has_cuda = (probe or default_cuda_probe)()
    use_cpu = choice == "cpu" or (choice == "auto" and not has_cuda)
    if use_cpu:
        return WhisperRuntime(cpu_model or "small.en", "cpu", cpu_compute, False)
    return WhisperRuntime(
        cuda_model or DEFAULT_CUDA_MODEL,
        "cuda",
        cuda_compute,
        choice == "auto",
    )


def build_initial_prompt(
    recent: Sequence[str],
    vocabulary: Sequence[str],
    *,
    max_chars: int = _PROMPT_CHARS,
) -> str:
    """Short decoder bias: vocabulary first, then the tail of the transcript."""
    vocab_items: list[str] = []
    for item in vocabulary:
        text = " ".join(str(item).split())
        if text and text not in vocab_items:
            vocab_items.append(text)
    vocab = ", ".join(vocab_items)
    tail = " ".join(" ".join(str(part) for part in recent).split())
    if not vocab and not tail:
        return ""
    if not tail:
        return vocab[:max_chars]
    if not vocab:
        return tail[-max_chars:]
    room = max_chars - len(vocab) - 1
    if room < 24:
        return vocab[:max_chars]
    if len(tail) > room:
        tail = tail[-room:]
    return f"{vocab} {tail}"


class FasterWhisperTranscriber:
    """One shared Whisper model. Callers serialize transcribe if needed."""

    def __init__(
        self,
        model_size: str,
        device: str,
        compute_type: str,
        language: str | None = "en",
        *,
        model_factory: Callable[[], object] | None = None,
        fallback_factory: Callable[[], object] | None = None,
        beam_size: int = 5,
        allow_cpu_fallback: bool = False,
        cpu_model_size: str | None = None,
        cpu_compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language or None
        self.beam_size = int(beam_size)
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self._cpu_model_size = cpu_model_size or "small.en"
        self._cpu_compute_type = cpu_compute_type or "int8"
        self._model_factory = model_factory
        self._fallback_factory = fallback_factory
        self._model: object | None = None
        self._fell_back = False
        self._lock = threading.Lock()

    @property
    def active_model(self) -> str:
        return self.model_size

    @property
    def active_device(self) -> str:
        return self.device

    @classmethod
    def from_config(cls, config: object, *, probe: Callable[[], bool] | None = None) -> FasterWhisperTranscriber:
        runtime = select_whisper_runtime(
            getattr(config, "whisper_cuda_model"),
            getattr(config, "whisper_cpu_model"),
            device=getattr(config, "whisper_device", "auto"),
            probe=probe,
            cpu_compute_type=getattr(config, "whisper_compute_type", "int8"),
            cuda_compute_type=getattr(config, "whisper_cuda_compute_type", "float16"),
        )
        language = getattr(config, "whisper_language", "en")
        return cls(
            runtime.model_size,
            runtime.device,
            runtime.compute_type,
            language,
            beam_size=int(getattr(config, "whisper_beam_size", 5)),
            allow_cpu_fallback=runtime.allow_cpu_fallback,
            cpu_model_size=getattr(config, "whisper_cpu_model", "small.en"),
            cpu_compute_type=getattr(config, "whisper_compute_type", "int8"),
        )

    def transcribe_pcm(
        self,
        pcm: bytes,
        sample_rate: int,
        initial_prompt: str | None = None,
        *,
        channels: int = 1,
        sample_width: int = 2,
    ) -> str:
        if not pcm:
            return ""
        audio = to_float32_mono_16k(
            pcm,
            sample_rate,
            channels=channels,
            sample_width=sample_width,
        )
        return self.transcribe_audio(audio, initial_prompt=initial_prompt)

    def transcribe_audio(self, audio: np.ndarray, initial_prompt: str | None = None) -> str:
        samples = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
        if samples.size == 0:
            return ""
        with self._lock:
            try:
                return self._run(self._ensure_model(), samples, initial_prompt)
            except Exception as exc:
                if not self._can_fallback():
                    raise
                self._fallback(exc, "transcribe")
                return self._run(self._ensure_model(), samples, initial_prompt)

    def _can_fallback(self) -> bool:
        return self.allow_cpu_fallback and self.device == "cuda" and not self._fell_back

    def _fallback(self, exc: BaseException, stage: str) -> None:
        cpu_model = self._cpu_model_size or "small.en"
        cpu_compute = self._cpu_compute_type or "int8"
        logger.warning(
            "CUDA %s failed (%s). The GPU is visible but the CUDA libraries "
            "(cublas/cudnn) are missing or do not match this CTranslate2 build. "
            "Falling back to CPU model %s (%s). No CUDA_VISIBLE_DEVICES setting is required.",
            stage,
            exc,
            cpu_model,
            cpu_compute,
        )
        self._fell_back = True
        self.allow_cpu_fallback = False
        self.device = "cpu"
        self.model_size = cpu_model
        self.compute_type = cpu_compute
        self._model = None

    def _run(self, model: object, audio: np.ndarray, initial_prompt: str | None) -> str:
        prompt = (initial_prompt or "").strip() or None
        segments, _info = model.transcribe(  # type: ignore[attr-defined]
            audio,
            language=self.language,
            vad_filter=True,
            beam_size=self.beam_size,
            temperature=DEFAULT_TEMPERATURES,
            condition_on_previous_text=True,
            initial_prompt=prompt,
            without_timestamps=True,
        )
        parts = []
        for segment in segments:
            piece = (getattr(segment, "text", "") or "").strip()
            if piece:
                parts.append(piece)
        return " ".join(parts).strip()

    def _ensure_model(self) -> object:
        if self._model is not None:
            return self._model
        try:
            self._model = self._build()
        except Exception as exc:
            if not self._can_fallback():
                raise
            self._fallback(exc, "model load")
            self._model = self._build()
        return self._model

    def _build(self) -> object:
        if self._fell_back and self._fallback_factory is not None:
            return self._fallback_factory()
        if not self._fell_back and self._model_factory is not None:
            return self._model_factory()
        prepare_windows_cuda_dlls()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. On Windows: pip install faster-whisper"
            ) from exc
        return WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )


# Silero imports faster-whisper on its own, after this module has loaded.
prepare_windows_cuda_dlls()
