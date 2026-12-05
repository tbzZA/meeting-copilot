"""The example config is the contract: one model key, nothing saved by default."""

from pathlib import Path

import re

import pytest

from meeting_copilot.config import (
    DEFAULT_MODEL,
    DEFAULT_VOCABULARY,
    ConfigError,
    config_from_dict,
    load_config,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "config.example.toml"


def test_example_file_has_one_model_and_private_defaults():
    text = EXAMPLE.read_text(encoding="utf-8")
    config = load_config(EXAMPLE)
    assert config.model == DEFAULT_MODEL == "grok-4.20-non-reasoning"
    assert config.save_transcripts is False
    assert config.retrieval_enabled is False
    assert config.llm_base_url == "https://api.x.ai/v1"
    assert config.host == "127.0.0.1"
    assert config.whisper_device == "auto"
    assert config.whisper_cpu_model == "small.en"
    assert config.whisper_cuda_model == "large-v3-turbo"
    assert config.whisper_compute_type == "int8"
    assert config.whisper_cuda_compute_type == "float16"
    assert config.whisper_beam_size == 5
    assert config.silence_ms == 700
    assert config.max_utterance_s == 12
    assert config.merge_gap_s == 3
    assert config.frame_ms == 100
    assert config.max_tokens == 350
    assert config.questions_from == "them"
    assert config.min_words == 5
    assert config.context_utterances == 2
    assert config.help_with_my_questions is False
    assert config.whisper_vocabulary == DEFAULT_VOCABULARY
    assert "NIST" in config.whisper_vocabulary
    assert "LLM" in config.whisper_vocabulary
    assert "cyber" in config.whisper_vocabulary
    assert text.count('model = "grok-4.20-non-reasoning"') == 1
    assert "api_key =" not in text.lower()
    assert "XAI_API_KEY" in text

    import tomllib

    raw = tomllib.loads(text)
    found = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                here = path + [key]
                if key == "model":
                    found.append(here)
                walk(value, here)

    walk(raw, [])
    assert found == [["model"]]


def test_second_model_key_is_rejected():
    with pytest.raises(ConfigError, match="only once"):
        config_from_dict(
            {
                "model": "grok-4.20-non-reasoning",
                "llm": {"model": "grok-4.7"},
            }
        )


def test_non_loopback_host_is_rejected():
    with pytest.raises(ConfigError, match="loopback"):
        config_from_dict({"sidecar": {"host": "0.0.0.0"}})


def test_stt_device_and_silence_window_are_bounded():
    with pytest.raises(ConfigError, match="auto, cpu, or cuda"):
        config_from_dict({"stt": {"device": "gpu"}})
    with pytest.raises(ConfigError, match="silence_ms"):
        config_from_dict({"stt": {"silence_ms": 500}})
    with pytest.raises(ConfigError, match="silence_ms"):
        config_from_dict({"stt": {"silence_ms": 900}})
    assert config_from_dict({"stt": {"silence_ms": 600}}).silence_ms == 600
    assert config_from_dict({"stt": {"silence_ms": 800}}).silence_ms == 800
    with pytest.raises(ConfigError, match="vocabulary"):
        config_from_dict({"stt": {"vocabulary": ["NIST", ""]}})


def test_trigger_question_source_is_them_me_or_both():
    assert config_from_dict({"trigger": {"questions_from": "both"}}).questions_from == "both"
    assert config_from_dict({"trigger": {"questions_from": "me"}}).questions_from == "me"
    assert config_from_dict({"trigger": {"questions_from": "Them"}}).questions_from == "them"
    assert config_from_dict({"trigger": {"help_with_my_questions": True}}).help_with_my_questions is True
    assert config_from_dict({"trigger": {"min_words": 3}}).min_words == 3
    assert config_from_dict({"trigger": {"context_utterances": 1}}).context_utterances == 1
    assert config_from_dict({}).max_tokens == 350
    assert config_from_dict({}).questions_from == "them"
    with pytest.raises(ConfigError, match="questions_from"):
        config_from_dict({"trigger": {"questions_from": "all"}})


def test_chunk_ms_is_an_alias_for_the_capture_frame():
    assert config_from_dict({"audio": {"chunk_ms": 80}}).frame_ms == 80
    assert config_from_dict({"audio": {"frame_ms": 50, "chunk_ms": 80}}).frame_ms == 50


def test_missing_explicit_file_errors_and_omitted_path_uses_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_config().model == DEFAULT_MODEL
    assert load_config().save_transcripts is False
    assert load_config().whisper_cpu_model == "small.en"
    assert load_config().whisper_cuda_model == "large-v3-turbo"
    assert config_from_dict({}).whisper_cuda_model == "large-v3-turbo"
    assert load_config().whisper_device == "auto"
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")


def test_gpu_extra_adds_cublas_and_cudnn_9_without_dropping_base_deps():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert any(item.startswith("faster-whisper") for item in deps)
    assert any(item.startswith("soxr") for item in deps)
    assert any(item.startswith("scipy") for item in deps)
    extras = data["project"]["optional-dependencies"]
    assert extras["gpu"] == ["nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10"]
    assert "pyaudiowpatch>=0.2.12.7" in extras["windows"]


def test_source_tree_has_no_live_api_key():
    secret = re.compile(r"xai-[a-z0-9]{8,}|sk-[a-z0-9]{8,}")
    allowed_suffixes = {".py", ".toml", ".js", ".rs", ".html", ".md", ".css", ".json", ".svg"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in allowed_suffixes:
            continue
        if "tests" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        assert secret.search(text) is None, path
