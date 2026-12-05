"""Browser panel: --panel, Edge discovery, static ui/, controls without Tauri."""

import json
import struct
import threading
from http.client import HTTPConnection
from pathlib import Path

from meeting_copilot.config import Config
from meeting_copilot.panel import find_edge, open_panel
from meeting_copilot.pipeline import Pipeline
from meeting_copilot.server import make_server, resolve_ui_file, serve
from meeting_copilot.trigger import TriggerDetector
from meeting_copilot import panel

ROOT = Path(__file__).resolve().parents[1]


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


def _hide_edge(monkeypatch, directory: Path) -> None:
    """Point every Edge lookup at an empty directory and an empty PATH hit."""
    monkeypatch.setattr(panel.shutil, "which", lambda _name: None)
    monkeypatch.setattr(panel, "_LITERAL_EDGE_PATHS", ())
    for key in panel._EDGE_ENV_KEYS:
        monkeypatch.setenv(key, str(directory))


def test_panel_flag_defaults_off():
    from meeting_copilot.__main__ import build_parser

    args = build_parser().parse_args([])
    assert args.panel is False
    assert args.config is None


def test_panel_flag_parses_with_config():
    from meeting_copilot.__main__ import build_parser

    args = build_parser().parse_args(["--panel", "--config", "config.toml"])
    assert args.panel is True
    assert args.config == Path("config.toml")


def test_main_panel_passes_the_flag(monkeypatch, tmp_path):
    from meeting_copilot.__main__ import main

    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_serve(config, panel=False):
        seen["panel"] = panel
        seen["port"] = config.port

    monkeypatch.setattr("meeting_copilot.__main__.serve", fake_serve)
    assert main(["--panel"]) == 0
    assert seen == {"panel": True, "port": 8765}


def test_main_without_panel_stays_headless(monkeypatch, tmp_path):
    from meeting_copilot.__main__ import main

    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_serve(config, panel=False):
        seen["panel"] = panel

    monkeypatch.setattr("meeting_copilot.__main__.serve", fake_serve)
    assert main([]) == 0
    assert seen["panel"] is False


def test_main_panel_loads_config_port(monkeypatch, tmp_path):
    from meeting_copilot.__main__ import main

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'model = "grok-4.20-non-reasoning"\n[sidecar]\nhost = "127.0.0.1"\nport = 9876\n',
        encoding="utf-8",
    )
    seen = {}

    def fake_serve(config, panel=False):
        seen["panel"] = panel
        seen["port"] = config.port

    monkeypatch.setattr("meeting_copilot.__main__.serve", fake_serve)
    assert main(["--config", str(cfg), "--panel"]) == 0
    assert seen == {"panel": True, "port": 9876}


def test_panel_bad_config_does_not_open_anything(monkeypatch, tmp_path):
    from meeting_copilot.__main__ import main

    called = {"serve": False}

    def fake_serve(config, panel=False):
        called["serve"] = True

    monkeypatch.setattr("meeting_copilot.__main__.serve", fake_serve)
    missing = tmp_path / "missing.toml"
    assert main(["--panel", "--config", str(missing)]) == 2
    assert called["serve"] is False


def test_find_edge_prefers_path(monkeypatch):
    def which(name):
        return r"C:\Tools\msedge.EXE" if name == "msedge" else None

    monkeypatch.setattr(panel.shutil, "which", which)
    assert find_edge() == r"C:\Tools\msedge.EXE"


def test_find_edge_accepts_msedge_exe_on_path(monkeypatch):
    def which(name):
        return r"D:\bin\msedge.exe" if name == "msedge.exe" else None

    monkeypatch.setattr(panel.shutil, "which", which)
    assert find_edge() == r"D:\bin\msedge.exe"


def test_find_edge_uses_program_files(monkeypatch, tmp_path):
    edge = tmp_path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    edge.parent.mkdir(parents=True)
    edge.write_bytes(b"MZ")
    monkeypatch.setattr(panel.shutil, "which", lambda _name: None)
    for key in panel._EDGE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr(panel, "_LITERAL_EDGE_PATHS", ())
    assert find_edge() == str(edge)


def test_find_edge_prefers_program_files_x86(monkeypatch, tmp_path):
    x86 = tmp_path / "x86"
    primary = tmp_path / "primary"
    for root in (x86, primary):
        path = root / "Microsoft" / "Edge" / "Application" / "msedge.exe"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"MZ")
    monkeypatch.setattr(panel.shutil, "which", lambda _name: None)
    for key in panel._EDGE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ProgramFiles(x86)", str(x86))
    monkeypatch.setenv("ProgramFiles", str(primary))
    monkeypatch.setattr(panel, "_LITERAL_EDGE_PATHS", ())
    assert find_edge() == str(x86 / "Microsoft" / "Edge" / "Application" / "msedge.exe")


def test_literal_program_files_paths_are_searched(monkeypatch):
    for key in panel._EDGE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    texts = [str(path) for path in panel._edge_candidates()]
    assert any(text.endswith("msedge.exe") and "Program Files (x86)" in text for text in texts)
    assert any(
        text.endswith("msedge.exe") and "Program Files" in text and "(x86)" not in text
        for text in texts
    )


def test_find_edge_missing(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    _hide_edge(monkeypatch, empty)
    assert find_edge() is None


def test_open_panel_launches_edge_app_window(monkeypatch, tmp_path):
    edge = tmp_path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    edge.parent.mkdir(parents=True)
    edge.write_bytes(b"MZ")
    monkeypatch.setattr(panel.shutil, "which", lambda _name: None)
    for key in panel._EDGE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr(panel, "_LITERAL_EDGE_PATHS", ())
    spawned = {}

    def popen(args, **kwargs):
        spawned["args"] = list(args)
        spawned["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(panel.subprocess, "Popen", popen)
    monkeypatch.setattr(
        panel.webbrowser,
        "open",
        lambda url: (_ for _ in ()).throw(AssertionError(url)),
    )
    assert open_panel("http://127.0.0.1:8765") == "edge"
    assert spawned["args"] == [
        str(edge),
        "--app=http://127.0.0.1:8765",
        "--window-size=1200,850",
    ]
    assert "tauri" not in " ".join(spawned["args"]).lower()
    assert spawned["kwargs"].get("shell") in (None, False)


def test_open_panel_falls_back_to_default_browser(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    _hide_edge(monkeypatch, empty)

    def popen(*_args, **_kwargs):
        raise AssertionError("subprocess should not run when Edge is missing")

    monkeypatch.setattr(panel.subprocess, "Popen", popen)
    opened = {}
    monkeypatch.setattr(panel.webbrowser, "open", lambda url: opened.setdefault("url", url) or True)
    assert open_panel("http://127.0.0.1:8765") == "browser"
    assert opened["url"] == "http://127.0.0.1:8765"


def test_open_panel_falls_back_when_edge_fails_to_spawn(monkeypatch):
    monkeypatch.setattr(panel, "find_edge", lambda: r"C:\missing\msedge.exe")

    def popen(*_args, **_kwargs):
        raise OSError("blocked")

    monkeypatch.setattr(panel.subprocess, "Popen", popen)
    opened = {}
    monkeypatch.setattr(panel.webbrowser, "open", lambda url: opened.setdefault("url", url) or True)
    assert open_panel("http://127.0.0.1:8765") == "browser"
    assert opened["url"] == "http://127.0.0.1:8765"


def test_serve_panel_opens_the_bound_url(monkeypatch):
    class FakeServer:
        def __init__(self) -> None:
            self.server_address = ("127.0.0.1", 8765)
            self.bridge = self
            self.closed = False

        def close(self) -> None:
            self.closed = True

        def serve_forever(self) -> None:
            return

        def shutdown(self) -> None:
            return

        def server_close(self) -> None:
            self.closed = True

    monkeypatch.setattr("meeting_copilot.server.make_server", lambda _config: FakeServer())
    opened = {}
    monkeypatch.setattr(
        "meeting_copilot.panel.open_panel",
        lambda url: opened.setdefault("url", url) or "browser",
    )
    serve(Config(), panel=True)
    assert opened["url"] == "http://127.0.0.1:8765"


def test_resolve_ui_file_stays_inside_the_ui_directory(tmp_path):
    root = tmp_path / "ui"
    root.mkdir()
    (root / "index.html").write_text("<p>panel</p>", encoding="utf-8")
    (root / "app.js").write_text("var x = 1;\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("nope", encoding="utf-8")
    assert resolve_ui_file(root, "/").name == "index.html"
    assert resolve_ui_file(root, "/index.html").name == "index.html"
    assert resolve_ui_file(root, "/app.js?v=1").name == "app.js"
    assert resolve_ui_file(root, "/../secret.txt") is None
    assert resolve_ui_file(root, "/%2e%2e/secret.txt") is None
    assert resolve_ui_file(root, "/app.js/../../secret.txt") is None
    assert resolve_ui_file(root, "/missing.js") is None


def _http(httpd, method, path, body=None, origin=None):
    host, port = httpd.server_address[:2]
    conn = HTTPConnection(host, port, timeout=2)
    headers = {}
    raw = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        raw = json.dumps(body).encode("utf-8")
    if origin:
        headers["Origin"] = origin
    conn.request(method, path, body=raw, headers=headers)
    response = conn.getresponse()
    payload = response.read()
    status = response.status
    ctype = response.getheader("Content-Type") or ""
    conn.close()
    return status, payload, ctype


def test_static_ui_and_browser_controls_without_tauri():
    cap = FakeCap()
    httpd = make_server(Config(host="127.0.0.1", port=0), _pipeline(), capturer=cap)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = httpd.server_address[:2]
        origin = f"http://{host}:{port}"

        status, body, ctype = _http(httpd, "GET", "/", origin=origin)
        assert status == 200
        assert "text/html" in ctype
        assert b"app.js" in body
        assert b"__TAURI__" in body
        assert b"MeetingCopilot.bootLive" in body

        status, script, ctype = _http(httpd, "GET", "/app.js", origin=origin)
        assert status == 200
        assert "javascript" in ctype
        assert b"function tauriEventApi" in script
        assert b"window.__TAURI__" in script
        assert b"bindPageHotkey" in script
        assert b"/control" in script
        assert b"mergeLines" in script
        assert b"stt_model" in script
        assert b"stt-status" in script

        status, css, ctype = _http(httpd, "GET", "/styles.css", origin=origin)
        assert status == 200
        assert "text/css" in ctype
        assert b"--accent" in css

        status, icon, ctype = _http(httpd, "GET", "/icon.svg", origin=origin)
        assert status == 200
        assert "svg" in ctype
        assert b"<svg" in icon

        status, _body, _ctype = _http(httpd, "GET", "/../pyproject.toml", origin=origin)
        assert status == 404
        status, _body, _ctype = _http(httpd, "GET", "/%2e%2e/pyproject.toml", origin=origin)
        assert status == 404

        status, health, ctype = _http(httpd, "GET", "/health", origin=origin)
        assert status == 200
        assert "json" in ctype
        assert json.loads(health)["ok"] is True
        assert "XAI_API_KEY" not in health.decode("utf-8")

        status, payload, _ctype = _http(
            httpd,
            "POST",
            "/control",
            {"action": "start", "consent": True},
            origin=origin,
        )
        assert status == 200
        assert json.loads(payload)["session_active"] is True
        assert cap.started == 1

        status, payload, _ctype = _http(
            httpd, "POST", "/control", {"action": "pause"}, origin=origin
        )
        assert status == 200
        assert json.loads(payload)["paused"] is True

        status, payload, _ctype = _http(
            httpd, "POST", "/control", {"action": "mute"}, origin=origin
        )
        assert status == 200
        assert json.loads(payload)["muted"] is True

        status, payload, _ctype = _http(
            httpd, "POST", "/control", {"action": "clear"}, origin=origin
        )
        assert status == 200
        snap = json.loads(payload)
        assert snap["transcript"] == []
        assert snap["questions"] == []
        assert "insights" not in snap
        assert snap["session_active"] is True
        assert snap["paused"] is True
        assert snap["muted"] is True
        assert cap.started == 1
    finally:
        httpd.shutdown()
        httpd.server_close()
        httpd.bridge.close()


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def test_tauri_icons_are_referenced():
    conf = json.loads((ROOT / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    listed = conf["bundle"]["icon"]
    expected = {
        "icons/32x32.png": (32, 32),
        "icons/128x128.png": (128, 128),
        "icons/128x128@2x.png": (256, 256),
        "icons/icon.png": (512, 512),
    }
    for name, size in expected.items():
        assert name in listed
        assert _png_size(ROOT / "src-tauri" / name) == size
    assert "icons/icon.ico" in listed
    assert "icons/icon.icns" in listed
    ico = (ROOT / "src-tauri" / "icons" / "icon.ico").read_bytes()
    icns = (ROOT / "src-tauri" / "icons" / "icon.icns").read_bytes()
    assert ico[:4] == b"\x00\x00\x01\x00"
    assert icns[:4] == b"icns"


def test_start_panel_cmd_uses_the_venv_interpreter():
    raw = (ROOT / "start-panel.cmd").read_bytes()
    assert b"\r\n" in raw
    assert raw.replace(b"\r\n", b"").count(b"\n") == 0
    text = raw.replace(b"\r\n", b"\n").decode("utf-8")
    cublas = (
        r'if exist "%~dp0.venv\Lib\site-packages\nvidia\cublas\bin" '
        r'set "PATH=%~dp0.venv\Lib\site-packages\nvidia\cublas\bin;%PATH%"'
    )
    cudnn = (
        r'if exist "%~dp0.venv\Lib\site-packages\nvidia\cudnn\bin" '
        r'set "PATH=%~dp0.venv\Lib\site-packages\nvidia\cudnn\bin;%PATH%"'
    )
    assert 'cd /d "%~dp0"' in text
    assert 'call ".venv\\Scripts\\activate.bat"' in text
    assert cublas in text
    assert cudnn in text
    assert text.index('call ".venv\\Scripts\\activate.bat"') < text.index(cublas)
    assert text.index(cublas) < text.index(cudnn)
    assert text.index(cudnn) < text.index("meeting_copilot --panel")
    assert '.venv\\Scripts\\python.exe" -m meeting_copilot --panel --config config.toml' in text
    assert "signed python.exe" in text
    assert "tauri" in text.lower()
