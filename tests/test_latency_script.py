"""The latency script stays offline unless a key is provided to the live path."""

import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "latency_test", ROOT / "scripts" / "latency_test.py"
)
assert SPEC and SPEC.loader
latency_test = importlib.util.module_from_spec(SPEC)
sys.modules["latency_test"] = latency_test
SPEC.loader.exec_module(latency_test)


def test_dry_run_does_not_touch_the_network(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    def boom(*_args, **_kwargs):
        raise AssertionError("network")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    results = latency_test.run_models(
        ["grok-4.20-non-reasoning", "grok-4.7"],
        dry_run=None,
    )
    assert [row.model for row in results] == ["grok-4.20-non-reasoning", "grok-4.7"]
    assert all(row.dry_run and row.error is None and row.chars > 0 for row in results)


def test_dry_run_flag_wins_over_a_key(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "xai-placeholdersecret")

    def boom(*_args, **_kwargs):
        raise AssertionError("network")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    results = latency_test.run_models(
        ["grok-4.20-non-reasoning"],
        dry_run=True,
    )
    assert results[0].dry_run is True


def test_live_path_times_a_mocked_stream():
    seen = {}

    class Response:
        status = 200

        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"Confirm "}}]}\n'
            yield b'data: {"choices":[{"delta":{"content":"the date."}}]}\n'
            yield b"data: [DONE]\n"

        def read(self):
            return b""

        def close(self):
            return None

    def opener(request, timeout=None):
        seen["body"] = json.loads(request.data.decode("utf-8"))
        seen["url"] = request.full_url
        return Response()

    results = latency_test.run_models(
        ["grok-4.20-non-reasoning", "grok-4.7"],
        api_key="xai-placeholdersecret",
        dry_run=False,
        opener=opener,
    )
    assert all(row.dry_run is False and row.error is None for row in results)
    assert results[0].ttft_ms is not None and results[0].ttft_ms >= 0
    assert results[0].total_ms >= results[0].ttft_ms
    assert results[0].chars == len("Confirm the date.")
    assert seen["body"]["model"] == "grok-4.7" or seen["body"]["model"] == "grok-4.20-non-reasoning"
    assert seen["url"].startswith("https://api.x.ai/v1/chat/completions")
    # Both models were requested; the last call is the second model.
    assert seen["body"]["model"] == "grok-4.7"
    assert seen["body"]["stream"] is True
