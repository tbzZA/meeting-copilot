"""Consent gate and the loopback control API. Capture is a fake."""

import json
import threading
from http.client import HTTPConnection

import pytest

from meeting_copilot.audio import WasapiCapturer
from meeting_copilot.config import Config
from meeting_copilot.server import make_server
from meeting_copilot.pipeline import Pipeline
from meeting_copilot.trigger import TriggerDetector


class FakeLLM:
    def stream_suggestion(self, messages):
        yield "ok"

class FakeCap:
    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0

    def start(self, callback) -> None:
        self.started += 1
        self.callback = callback

    def stop(self) -> None:
        self.stopped += 1


def _pipeline() -> Pipeline:
    return Pipeline(
        model="grok-4.20-non-reasoning",
        transcriber=None,
        llm=FakeLLM(),
        triggers=TriggerDetector(),
    )


@pytest.fixture()
def running():
    cap = FakeCap()
    httpd = make_server(Config(host="127.0.0.1", port=0), _pipeline(), capturer=cap)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd, cap
    finally:
        httpd.shutdown()
        httpd.server_close()
        httpd.bridge.close()


def _request(httpd, method, path, body=None, origin=None):
    host, port = httpd.server_address[:2]
    conn = HTTPConnection(host, port, timeout=2)
    headers = {"Content-Type": "application/json"}
    if origin:
        headers["Origin"] = origin
    raw = json.dumps(body).encode("utf-8") if body is not None else None
    conn.request(method, path, body=raw, headers=headers)
    response = conn.getresponse()
    payload = response.read().decode("utf-8")
    conn.close()
    return response.status, payload


def test_health_does_not_leak_a_key(running, monkeypatch):
    httpd, _cap = running
    monkeypatch.setenv("XAI_API_KEY", "xai-placeholdersecret")
    status, payload = _request(httpd, "GET", "/health")
    assert status == 200
    body = json.loads(payload)
    assert body["ok"] is True
    assert body["model"] == "grok-4.20-non-reasoning"
    assert body["llm_configured"] is True
    assert body["stt_model"] == ""
    assert body["stt_device"] == ""
    assert body["merge_gap_s"] == 3
    assert "placeholdersecret" not in payload
    assert "xai-" not in payload


def test_health_reports_the_loaded_whisper_device():
    class Transcriber:
        active_model = "small.en"
        active_device = "cpu"

    cap = FakeCap()
    pipeline = Pipeline(
        model="grok-4.20-non-reasoning",
        transcriber=Transcriber(),
        llm=FakeLLM(),
        triggers=TriggerDetector(),
        vad_backend="energy",
    )
    httpd = make_server(Config(host="127.0.0.1", port=0), pipeline, capturer=cap)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        status, payload = _request(httpd, "GET", "/health")
        assert status == 200
        body = json.loads(payload)
        assert body["stt_model"] == "small.en"
        assert body["stt_device"] == "cpu"
        assert "small.en" in payload
    finally:
        httpd.shutdown()
        httpd.server_close()
        httpd.bridge.close()


def test_capture_requires_consent_and_a_local_origin(running):
    httpd, cap = running
    status, payload = _request(httpd, "POST", "/control", {"action": "start"})
    assert status == 409
    assert "consent" in payload
    assert cap.started == 0
    assert httpd.pipeline.session_active is False

    status, _payload = _request(
        httpd,
        "POST",
        "/control",
        {"action": "start", "consent": True},
        origin="http://evil.example",
    )
    assert status == 403
    assert cap.started == 0

    status, payload = _request(
        httpd, "POST", "/control", {"action": "start", "consent": True}
    )
    assert status == 200
    assert json.loads(payload)["session_active"] is True
    assert cap.started == 1

    status, _payload = _request(httpd, "POST", "/control", {"action": "pause"})
    assert httpd.pipeline.paused is True
    status, _payload = _request(httpd, "POST", "/control", {"action": "end"})
    assert httpd.pipeline.session_active is False
    assert cap.stopped == 1

    _request(httpd, "POST", "/control", {"action": "start", "consent": True})
    assert cap.started == 2


def test_windows_capturer_reports_unavailable_on_linux():
    httpd = make_server(
        Config(host="127.0.0.1", port=0),
        _pipeline(),
        capturer=WasapiCapturer(),
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        status, payload = _request(
            httpd, "POST", "/control", {"action": "start", "consent": True}
        )
        assert status == 200
        body = json.loads(payload)
        assert body["session_active"] is True
        assert "Windows" in (body["audio_error"] or "")
        health_status, health = _request(httpd, "GET", "/health")
        assert health_status == 200
        assert json.loads(health)["audio"] == "unavailable"
    finally:
        httpd.shutdown()
        httpd.server_close()
        httpd.bridge.close()


def test_questions_from_is_live_on_health_and_survives_clear(running):
    httpd, _cap = running
    status, payload = _request(httpd, "GET", "/health")
    assert status == 200
    assert json.loads(payload)["questions_from"] == "them"
    _request(httpd, "POST", "/control", {"action": "start", "consent": True})
    status, payload = _request(
        httpd, "POST", "/control", {"action": "questions_from", "value": "me"}
    )
    assert status == 200
    assert json.loads(payload)["questions_from"] == "me"
    _status, health = _request(httpd, "GET", "/health")
    assert json.loads(health)["questions_from"] == "me"
    status, payload = _request(httpd, "POST", "/control", {"action": "clear"})
    assert status == 200
    assert json.loads(payload)["questions"] == []
    assert json.loads(payload)["questions_from"] == "me"
    _status, health = _request(httpd, "GET", "/health")
    assert json.loads(health)["questions_from"] == "me"
    status, payload = _request(
        httpd, "POST", "/control", {"action": "questions_from", "value": "everyone"}
    )
    assert status == 400
    assert json.loads(payload)["error"] == "bad_questions_from"
    _status, health = _request(httpd, "GET", "/health")
    assert json.loads(health)["questions_from"] == "me"


def test_pause_and_mute_control_the_pipeline(running):
    httpd, _cap = running
    _request(httpd, "POST", "/control", {"action": "start", "consent": True})
    status, payload = _request(httpd, "POST", "/control", {"action": "pause"})
    assert status == 200
    body = json.loads(payload)
    assert body["paused"] is True
    assert httpd.pipeline.paused is True
    _status, health = _request(httpd, "GET", "/health")
    assert json.loads(health)["paused"] is True
    status, payload = _request(httpd, "POST", "/control", {"action": "resume"})
    assert json.loads(payload)["paused"] is False
    assert httpd.pipeline.paused is False
    status, payload = _request(httpd, "POST", "/control", {"action": "mute"})
    assert status == 200
    assert json.loads(payload)["muted"] is True
    assert httpd.pipeline.muted is True
    _status, health = _request(httpd, "GET", "/health")
    assert json.loads(health)["muted"] is True
    status, payload = _request(httpd, "POST", "/control", {"action": "unmute"})
    assert json.loads(payload)["muted"] is False
    assert httpd.pipeline.muted is False
