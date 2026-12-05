"""Load the single TOML config. The LLM model is one top-level key."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

# Alias of grok-4.20-0309-non-reasoning. Non-reasoning, chosen for speed.
# https://docs.x.ai/docs/models/grok-4.20-0309-non-reasoning (checked 2026-10-19)
DEFAULT_MODEL = "grok-4.20-non-reasoning"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# Names and terms Whisper should expect. The example config carries the same list.
DEFAULT_VOCABULARY = (
    "NIST",
    "LLM",
    "cyber",
    "SOC",
    "SIEM",
    "ransomware",
    "phishing",
    "zero trust",
    "CVE",
    "endpoint",
)


class ConfigError(ValueError):
    """The config file is missing or contradicts a v1 rule."""


@dataclass(frozen=True)
class Config:
    model: str = DEFAULT_MODEL
    hotkey: str = "Ctrl+Shift+Space"
    always_on_top: bool = True
    save_transcripts: bool = False
    transcripts_dir: str = "transcripts"
    sample_rate: int = 16000
    frame_ms: int = 100
    chunk_ms: int = 100
    silence_rms: float = 250.0
    loopback_device: str = ""
    mic_device: str = ""
    whisper_device: str = "auto"
    whisper_cuda_model: str = "large-v3-turbo"
    whisper_cpu_model: str = "small.en"
    whisper_compute_type: str = "int8"
    whisper_cuda_compute_type: str = "float16"
    whisper_language: str = "en"
    whisper_beam_size: int = 5
    silence_ms: int = 700
    max_utterance_s: float = 12.0
    merge_gap_s: float = 3.0
    whisper_vocabulary: tuple[str, ...] = DEFAULT_VOCABULARY
    debounce_s: float = 8.0
    min_gap_s: float = 2.0
    questions_from: str = "them"
    min_words: int = 5
    context_utterances: int = 2
    help_with_my_questions: bool = False
    llm_base_url: str = "https://api.x.ai/v1"
    temperature: float = 0.2
    max_tokens: int = 350
    retrieval_enabled: bool = False
    docs_dir: str = ""
    retrieval_top_k: int = 3
    host: str = "127.0.0.1"
    port: int = 8765


def load_config(path: Path | None = None) -> Config:
    """Load `path`, or ./config.toml if it exists, otherwise defaults.

    A path that was asked for and is missing is an error. Omitting the path
    is not: the sidecar can boot with defaults so the consent screen still opens.
    """
    if path is None:
        candidate = Path.cwd() / "config.toml"
        if not candidate.is_file():
            return Config()
        path = candidate
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"could not parse {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a table")
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> Config:
    _assert_single_model_key(raw)
    app = _table(raw, "app")
    audio = _table(raw, "audio")
    stt = _table(raw, "stt")
    trigger = _table(raw, "trigger")
    llm = _table(raw, "llm")
    retrieval = _table(raw, "retrieval")
    sidecar = _table(raw, "sidecar")

    model = raw.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("top-level `model` must be a non-empty string")

    host = _string(sidecar, "host", "127.0.0.1")
    if host not in LOOPBACK_HOSTS:
        raise ConfigError(
            "sidecar host must be loopback (127.0.0.1). "
            "The copilot does not listen on the network."
        )

    if "frame_ms" in audio:
        frame_ms = _int(audio, "frame_ms", 100, minimum=20, maximum=1000)
    elif "chunk_ms" in audio:
        frame_ms = _int(audio, "chunk_ms", 100, minimum=20, maximum=1000)
    else:
        frame_ms = 100
    device = _string(stt, "device", "auto").strip().lower()
    if device not in {"auto", "cpu", "cuda"}:
        raise ConfigError("stt.device must be auto, cpu, or cuda")
    silence_ms = _int(stt, "silence_ms", 700, minimum=600, maximum=800)

    cfg = Config(
        model=model.strip(),
        hotkey=_string(app, "hotkey", "Ctrl+Shift+Space"),
        always_on_top=_bool(app, "always_on_top", True),
        save_transcripts=_bool(app, "save_transcripts", False),
        transcripts_dir=_string(app, "transcripts_dir", "transcripts"),
        sample_rate=_int(audio, "sample_rate", 16000, minimum=8000),
        frame_ms=frame_ms,
        chunk_ms=frame_ms,
        silence_rms=float(_number(audio, "silence_rms", 250)),
        loopback_device=_string(audio, "loopback_device", ""),
        mic_device=_string(audio, "mic_device", ""),
        whisper_device=device,
        whisper_cuda_model=_string(stt, "cuda_model", "large-v3-turbo"),
        whisper_cpu_model=_string(stt, "cpu_model", "small.en"),
        whisper_compute_type=_string(stt, "compute_type", "int8"),
        whisper_cuda_compute_type=_string(stt, "cuda_compute_type", "float16"),
        whisper_language=_string(stt, "language", "en"),
        whisper_beam_size=_int(stt, "beam_size", 5, minimum=1, maximum=10),
        silence_ms=silence_ms,
        max_utterance_s=float(_number(stt, "max_utterance_s", 12.0, minimum=1, maximum=60)),
        merge_gap_s=float(_number(stt, "merge_gap_s", 3.0, minimum=0, maximum=30)),
        whisper_vocabulary=_string_list(stt, "vocabulary", DEFAULT_VOCABULARY),
        debounce_s=float(_number(trigger, "debounce_s", 8.0, minimum=0)),
        min_gap_s=float(_number(trigger, "min_gap_s", 2.0, minimum=0)),
        questions_from=_questions_from(trigger),
        min_words=_int(trigger, "min_words", 5, minimum=1, maximum=40),
        context_utterances=_int(trigger, "context_utterances", 2, minimum=0, maximum=6),
        help_with_my_questions=_bool(trigger, "help_with_my_questions", False),
        llm_base_url=_string(llm, "base_url", "https://api.x.ai/v1").rstrip("/"),
        temperature=float(_number(llm, "temperature", 0.2, minimum=0, maximum=2)),
        max_tokens=_int(llm, "max_tokens", 350, minimum=16),
        retrieval_enabled=_bool(retrieval, "enabled", False),
        docs_dir=_string(retrieval, "docs_dir", ""),
        retrieval_top_k=_int(retrieval, "top_k", 3, minimum=1),
        host=host,
        port=_int(sidecar, "port", 8765, minimum=0, maximum=65535),
    )
    if cfg.min_gap_s > cfg.debounce_s:
        raise ConfigError("trigger.min_gap_s cannot be greater than trigger.debounce_s")
    return cfg


def _questions_from(table: dict) -> str:
    value = _string(table, "questions_from", "them").strip().lower()
    if value not in {"them", "me", "both"}:
        raise ConfigError("trigger.questions_from must be them, me, or both")
    return value


def _assert_single_model_key(raw: dict) -> None:
    """The LLM model lives only at the top level. A second key would drift."""
    extras: list[str] = []

    def walk(node: object, path: list[str]) -> None:
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            here = path + [str(key)]
            if key == "model" and path:
                extras.append(".".join(here))
            walk(value, here)

    walk(raw, [])
    if extras:
        raise ConfigError(
            "The LLM model is set only once, as the top-level `model` key. "
            f"Remove: {', '.join(extras)}"
        )


def _table(raw: dict, name: str) -> dict:
    value = raw.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a table")
    return value


def _string(table: dict, key: str, default: str) -> str:
    if key not in table:
        return default
    value = table[key]
    if not isinstance(value, str):
        raise ConfigError(f"`{key}` must be a string")
    return value


def _string_list(table: dict, key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    if key not in table:
        return default
    value = table[key]
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ConfigError(f"`{key}` must be a list of non-empty strings")
    return tuple(item.strip() for item in value)


def _bool(table: dict, key: str, default: bool) -> bool:
    if key not in table:
        return default
    value = table[key]
    if not isinstance(value, bool):
        raise ConfigError(f"`{key}` must be true or false")
    return value


def _int(
    table: dict,
    key: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    number = _number(table, key, default, minimum=minimum, maximum=maximum)
    if isinstance(number, float) and not number.is_integer():
        raise ConfigError(f"`{key}` must be an integer")
    return int(number)


def _number(
    table: dict,
    key: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if key not in table:
        return default
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"`{key}` must be a number")
    if minimum is not None and value < minimum:
        raise ConfigError(f"`{key}` must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"`{key}` must be <= {maximum}")
    return value
