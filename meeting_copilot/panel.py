"""Browser panel. No Tauri, Rust, or compiled application executable.

Smart App Control blocks the unsigned Tauri shell. This mode uses the
loopback helper that is already running in-process and opens Microsoft
Edge (a signed browser) as an app window. If Edge is not installed, the
default browser is used instead. The signed ``python.exe`` from a normal
virtualenv is the only interpreter this path needs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import webbrowser
from pathlib import Path

# Checked before the hard-coded Program Files locations. A per-user install
# lives under LOCALAPPDATA; the machine-wide installs use Program Files.
_EDGE_ENV_KEYS = (
    "ProgramFiles(x86)",
    "ProgramFiles",
    "ProgramW6432",
    "LOCALAPPDATA",
)

_LITERAL_EDGE_PATHS = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

_EDGE_EXE_NAME = "msedge.exe"
_WINDOW_SIZE = "1200,850"


def format_panel_url(host: str, port: int) -> str:
    """URL the panel window should load. No trailing slash."""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}"


def find_edge() -> str | None:
    """Return Edge's executable, or None.

    PATH is first (``msedge`` and ``msedge.exe``), then the standard
    Program Files directories and the per-user LocalAppData location.
    """
    for name in ("msedge", _EDGE_EXE_NAME):
        found = shutil.which(name)
        if found:
            return found
    for candidate in _edge_candidates():
        if candidate.is_file():
            return str(candidate)
    return None


def open_panel(url: str) -> str:
    """Open ``url`` in an Edge app window, or the default browser.

    Returns ``"edge"`` or ``"browser"``. A missing Edge, or an Edge binary
    that fails to spawn, falls back to :func:`webbrowser.open`. This never
    starts Tauri, Cargo, or another compiled application executable.
    """
    edge = find_edge()
    if edge:
        try:
            subprocess.Popen(
                [edge, f"--app={url}", f"--window-size={_WINDOW_SIZE}"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            webbrowser.open(url)
            return "browser"
        return "edge"
    webbrowser.open(url)
    return "browser"


def _edge_candidates() -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        key = os.path.normcase(os.path.normpath(str(path)))
        if key in seen:
            return
        seen.add(key)
        found.append(path)

    for key in _EDGE_ENV_KEYS:
        root = os.environ.get(key, "").strip()
        if not root:
            continue
        add(Path(root) / "Microsoft" / "Edge" / "Application" / _EDGE_EXE_NAME)
    for literal in _LITERAL_EDGE_PATHS:
        add(Path(literal))
    return found
