"""python -m meeting_copilot"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meeting_copilot.config import ConfigError, load_config
from meeting_copilot.server import serve


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meeting-copilot",
        description=(
            "Local meeting-copilot helper (audio, Whisper, Grok). "
            "--panel serves the UI and opens a browser window; it does not start Tauri."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.toml. Defaults to ./config.toml if it exists.",
    )
    parser.add_argument(
        "--panel",
        action="store_true",
        help=(
            "Serve ui/ on the helper and open Edge "
            "(msedge --app=URL --window-size=1200,850), or the default browser. "
            "Does not start Tauri."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    try:
        serve(config, panel=args.panel)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
