"""Loopback HTTP sidecar: control, snapshot, a server-sent event stream, and the panel UI.

The browser never receives the API key. Capture starts only after a control
request that includes `"consent": true`, and it stops when the session ends.
``ui/`` is served from this same loopback port so a normal browser can run
the panel without Tauri.
"""

from __future__ import annotations

import json
import os
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from meeting_copilot.audio import AudioUnsupportedError, WasapiCapturer
from meeting_copilot.config import Config
from meeting_copilot.llm import GrokClient
from meeting_copilot.pipeline import Event, Pipeline, TranscriptStore
from meeting_copilot.retrieval import LocalRetriever
from meeting_copilot.stt import FasterWhisperTranscriber
from meeting_copilot.trigger import TriggerDetector

_MAX_BODY = 32_768
_ALLOWED_ORIGINS = {
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "null",
}
_UI_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".webp": "image/webp",
    ".map": "application/json; charset=utf-8",
}


class EventBus:
    """Fan-out of pipeline events. A slow panel drops the oldest event."""

    def __init__(self) -> None:
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        mailbox: queue.Queue = queue.Queue(maxsize=200)
        with self._lock:
            self._subs.append(mailbox)
        return mailbox

    def unsubscribe(self, mailbox: queue.Queue) -> None:
        with self._lock:
            if mailbox in self._subs:
                self._subs.remove(mailbox)

    def publish(self, event: Event) -> None:
        with self._lock:
            targets = list(self._subs)
        for mailbox in targets:
            try:
                mailbox.put_nowait(event)
            except queue.Full:
                try:
                    mailbox.get_nowait()
                except queue.Empty:
                    pass
                try:
                    mailbox.put_nowait(event)
                except queue.Full:
                    pass


class AudioBridge:
    """Keep WASAPI callbacks off the Whisper thread.

    The queue is short on purpose. If transcription falls behind, the oldest
    chunk is dropped so suggestions stay about the last thing said.
    """

    def __init__(self, pipeline: Pipeline, bus: EventBus, capturer) -> None:
        self.pipeline = pipeline
        self.bus = bus
        self.capturer = capturer
        self.audio_error = ""
        # Frames are short. Keep enough of them that one Whisper pass does not
        # drop the next utterance on the floor.
        self._chunks: queue.Queue = queue.Queue(maxsize=400)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, name="copilot-stt", daemon=True)
        self._worker.start()
        self._running_capture = False

    @property
    def capturing(self) -> bool:
        return self._running_capture

    def start_capture(self) -> None:
        if self._running_capture:
            return
        self.audio_error = ""
        try:
            self.capturer.start(self._enqueue)
        except AudioUnsupportedError as exc:
            self.audio_error = str(exc)
            return
        self._running_capture = True

    def stop_capture(self) -> None:
        if not self._running_capture:
            return
        self.capturer.stop()
        self._running_capture = False
        self._drain()

    def close(self) -> None:
        self.stop_capture()
        self._stop.set()

    def _enqueue(self, chunk) -> None:
        try:
            self._chunks.put_nowait(chunk)
        except queue.Full:
            try:
                self._chunks.get_nowait()
            except queue.Empty:
                pass
            try:
                self._chunks.put_nowait(chunk)
            except queue.Full:
                pass

    def _drain(self) -> None:
        while True:
            try:
                self._chunks.get_nowait()
            except queue.Empty:
                return

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                chunk = self._chunks.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                # Drop before the pipeline lock and before Whisper. Pause
                # stops both speakers. Mute stops only the microphone.
                if self.pipeline.paused:
                    continue
                if self.pipeline.muted and chunk.speaker == "Me":
                    continue
                self.pipeline.handle_audio(
                    chunk.speaker,
                    chunk.pcm,
                    chunk.sample_rate,
                    silent=chunk.silent,
                    channels=int(getattr(chunk, "channels", 1) or 1),
                    sample_width=int(getattr(chunk, "sample_width", 2) or 2),
                    emit=self.bus.publish,
                )
            except Exception:
                self.bus.publish(
                    Event(
                        "error",
                        {
                            "message": (
                                "Transcription failed. Audio stayed on this machine."
                            )
                        },
                    )
                )


def build_pipeline(config: Config, *, transcriber=None, llm=None, retriever=None) -> Pipeline:
    if transcriber is None:
        transcriber = FasterWhisperTranscriber.from_config(config)
    if llm is None:
        # Constructed lazily per suggestion so a missing key still lets the
        # panel and the transcript run. GrokClient raises on the first call.
        llm = _LazyGrok(config)
    if retriever is None:
        retriever = LocalRetriever(
            config.docs_dir,
            enabled=config.retrieval_enabled,
            top_k=config.retrieval_top_k,
        )
    directory = Path(config.transcripts_dir) if config.transcripts_dir else None
    store = TranscriptStore(enabled=config.save_transcripts, directory=directory)
    triggers = TriggerDetector(
        debounce_s=config.debounce_s,
        min_gap_s=config.min_gap_s,
        questions_from=config.questions_from,
        min_words=config.min_words,
        context_utterances=config.context_utterances,
        help_with_my_questions=config.help_with_my_questions,
    )
    return Pipeline(
        model=config.model,
        transcriber=transcriber,
        llm=llm,
        retriever=retriever,
        triggers=triggers,
        store=store,
        silence_ms=config.silence_ms,
        max_utterance_s=config.max_utterance_s,
        merge_gap_s=config.merge_gap_s,
        vocabulary=config.whisper_vocabulary,
        vad_backend="auto",
        silence_rms=config.silence_rms,
    )


class _LazyGrok:
    """Build the real client on the first suggestion, after the env is set."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client: GrokClient | None = None

    def stream_suggestion(self, messages):
        if self._client is None:
            self._client = GrokClient(
                self._config.model,
                os.environ.get("XAI_API_KEY", ""),
                base_url=self._config.llm_base_url,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
            )
        yield from self._client.stream_suggestion(messages)

    def close_stream(self) -> None:
        if self._client is not None:
            self._client.close_stream()


def make_server(
    config: Config,
    pipeline: Pipeline | None = None,
    *,
    capturer=None,
    bus: EventBus | None = None,
) -> ThreadingHTTPServer:
    pipeline = pipeline or build_pipeline(config)
    bus = bus or EventBus()
    capturer = capturer if capturer is not None else WasapiCapturer.from_config(config)
    bridge = AudioBridge(pipeline, bus, capturer)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            # Request lines can carry transcript text. Do not log them.
            return

        def do_OPTIONS(self) -> None:  # noqa: N802
            if not _origin_allowed(self.headers.get("Origin")):
                self._send(403, {"error": "origin"})
                return
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if not _origin_allowed(self.headers.get("Origin")):
                self._send(403, {"error": "origin"})
                return
            path = urlparse(self.path).path
            if path == "/health":
                self._send(200, _health(config, pipeline, bridge))
                return
            if path == "/state":
                self._send(200, pipeline.snapshot())
                return
            if path == "/events":
                self._events()
                return
            ui_file = resolve_ui_file(ui_directory(), self.path)
            if ui_file is not None:
                self._send_file(ui_file)
                return
            self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if not _origin_allowed(self.headers.get("Origin")):
                self._send(403, {"error": "origin"})
                return
            path = urlparse(self.path).path
            if path != "/control":
                self._send(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length") or "0")
            if length < 0 or length > _MAX_BODY:
                self._send(413, {"error": "body_too_large"})
                return
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send(400, {"error": "bad_json"})
                return
            if not isinstance(body, dict):
                self._send(400, {"error": "bad_json"})
                return
            status, payload = _control(body, pipeline, bus, bridge)
            self._send(status, payload)

        def _events(self) -> None:
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            mailbox = bus.subscribe()
            try:
                self._write_event(Event("snapshot", pipeline.snapshot()))
                while True:
                    try:
                        event = mailbox.get(timeout=15)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    self._write_event(event)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            finally:
                bus.unsubscribe(mailbox)

        def _write_event(self, event: Event) -> None:
            payload = json.dumps(event.data, ensure_ascii=False).encode("utf-8")
            self.wfile.write(f"event: {event.type}\ndata: ".encode("ascii") + payload + b"\n\n")
            self.wfile.flush()

        def _send_file(self, path: Path) -> None:
            try:
                raw = path.read_bytes()
            except OSError:
                self._send(404, {"error": "not_found"})
                return
            content_type = _UI_TYPES.get(path.suffix.lower(), "application/octet-stream")
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _cors(self) -> None:
            origin = self.headers.get("Origin")
            # Echo a known origin rather than *. The server is loopback-only,
            # and reflecting an arbitrary origin would widen a browser call.
            if origin and _origin_allowed(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

    httpd = ThreadingHTTPServer((config.host, config.port), Handler)
    httpd.bridge = bridge  # type: ignore[attr-defined]
    httpd.pipeline = pipeline  # type: ignore[attr-defined]
    return httpd


def _control(body: dict, pipeline: Pipeline, bus: EventBus, bridge: AudioBridge) -> tuple[int, dict]:
    action = body.get("action")
    if action == "start":
        if body.get("consent") is not True:
            return 409, {
                "error": "consent_required",
                "message": "Confirm the recording reminder before capture starts.",
            }
        event = pipeline.start_session()
        bridge.start_capture()
        bus.publish(event)
        payload = pipeline.snapshot()
        payload["audio_error"] = bridge.audio_error or None
        return 200, payload
    if action == "end":
        bridge.stop_capture()
        event = pipeline.end_session()
        bus.publish(event)
        return 200, pipeline.snapshot()
    if action == "pause":
        event = pipeline.set_paused(True)
    elif action == "resume":
        event = pipeline.set_paused(False)
    elif action == "toggle_pause":
        event = pipeline.set_paused(not pipeline.paused)
    elif action == "mute":
        event = pipeline.set_muted(True)
    elif action == "unmute":
        event = pipeline.set_muted(False)
    elif action == "toggle_mute":
        event = pipeline.set_muted(not pipeline.muted)
    elif action == "clear":
        event = pipeline.clear()
    elif action == "questions_from":
        try:
            event = pipeline.set_questions_from(body.get("value", body.get("questions_from")))
        except ValueError:
            return 400, {"error": "bad_questions_from"}
    else:
        return 400, {"error": "unknown_action"}
    bus.publish(event)
    return 200, pipeline.snapshot()


def _health(config: Config, pipeline: Pipeline, bridge: AudioBridge) -> dict:
    # Boolean only. The key itself is never copied into a response.
    configured = bool(os.environ.get("XAI_API_KEY", "").strip())
    return {
        "ok": True,
        "model": pipeline.model,
        "session_active": pipeline.session_active,
        "paused": pipeline.paused,
        "muted": pipeline.muted,
        "questions_from": pipeline.questions_from,
        "audio": (
            "unavailable" if bridge.audio_error else ("wasapi" if bridge.capturing else "idle")
        ),
        "audio_error": bridge.audio_error or None,
        "llm_configured": configured,
        "save_transcripts": config.save_transcripts,
        "retrieval": bool(config.retrieval_enabled),
        "hotkey": config.hotkey,
        "stt_model": _stt_value(pipeline, "active_model", "model_size"),
        "stt_device": _stt_value(pipeline, "active_device", "device"),
        "merge_gap_s": config.merge_gap_s,
    }


def _stt_value(pipeline: Pipeline, primary: str, fallback: str) -> str:
    transcriber = getattr(pipeline, "transcriber", None)
    if transcriber is None:
        return ""
    value = getattr(transcriber, primary, None)
    if not value:
        value = getattr(transcriber, fallback, "")
    return str(value or "")


def _origin_allowed(origin: str | None) -> bool:
    if not origin:
        return True
    if origin in _ALLOWED_ORIGINS:
        return True
    if origin.startswith("http://127.0.0.1:") or origin.startswith("http://localhost:"):
        return True
    return False


def ui_directory() -> Path:
    """Directory that holds index.html, app.js, and styles.css."""
    packaged = Path(__file__).resolve().parent.parent / "ui"
    if (packaged / "index.html").is_file():
        return packaged
    local = Path.cwd() / "ui"
    if (local / "index.html").is_file():
        return local
    return packaged


def resolve_ui_file(root: Path, url_path: str) -> Path | None:
    """Map a request path onto a file inside ``root``, or None.

    ``..``, absolute paths, and backslashes are rejected so the helper
    cannot be talked into reading the rest of the disk.
    """
    decoded = unquote(urlparse(url_path).path)
    if not decoded or "\\" in decoded or "\x00" in decoded:
        return None
    if decoded.startswith("//"):
        return None
    relative = Path("index.html") if decoded == "/" else Path(decoded.lstrip("/"))
    if relative.is_absolute() or any(part in ("..", "") for part in relative.parts):
        return None
    if relative.suffix.lower() not in _UI_TYPES:
        return None
    root_resolved = root.resolve()
    candidate = (root_resolved / relative).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _shutdown(httpd: ThreadingHTTPServer) -> None:
    httpd.bridge.close()  # type: ignore[attr-defined]
    httpd.server_close()


def serve(config: Config, *, panel: bool = False) -> None:
    httpd = make_server(config)
    host, port = httpd.server_address[:2]
    print(f"meeting-copilot sidecar on http://{host}:{port}", flush=True)
    if panel:
        _serve_panel(httpd, str(host), int(port))
        return
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown(httpd)


def _serve_panel(httpd: ThreadingHTTPServer, host: str, port: int) -> None:
    """Accept connections, then open the browser panel. No Tauri process."""
    from meeting_copilot.panel import format_panel_url, open_panel

    url = format_panel_url(host, port)
    print(f"meeting-copilot panel {url}", flush=True)
    worker = threading.Thread(target=httpd.serve_forever, name="copilot-http", daemon=True)
    worker.start()
    try:
        opened = open_panel(url)
        if opened == "edge":
            print(f"opened Edge at {url}", flush=True)
        else:
            print(f"Edge was not found; opened the default browser at {url}", flush=True)
        while worker.is_alive():
            worker.join(timeout=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        _shutdown(httpd)
