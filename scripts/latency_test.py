"""Time-to-first-token and total time for streaming Grok chat completions.

Default comparison is grok-4.20-non-reasoning (alias of
grok-4.20-0309-non-reasoning, non-reasoning, industry-leading speed) against
grok-4.7. The model list is configurable.

The key is read from XAI_API_KEY. When the variable is unset, or when
--dry-run is passed, the script does not open a socket and reports a mock
stream instead. A key, if present, is never printed.

Examples:
  python scripts/latency_test.py --dry-run
  python scripts/latency_test.py
  python scripts/latency_test.py --models grok-4.20-non-reasoning grok-4.7
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meeting_copilot.llm import GrokClient, LlmError  # noqa: E402

DEFAULT_MODELS = ["grok-4.20-non-reasoning", "grok-4.7"]
DEFAULT_PROMPT = (
    "In one sentence, what should I confirm before committing a date to a customer?"
)


@dataclass
class TimingResult:
    model: str
    ttft_ms: float | None
    total_ms: float | None
    chars: int
    dry_run: bool
    error: str | None = None


def mock_result(model: str, prompt: str) -> TimingResult:
    """A local stand-in so the script is usable with no key and no network."""
    started = time.perf_counter()
    text = (
        f"[dry-run] {model} would answer the prompt "
        f"({len(prompt)} chars) without calling the API."
    )
    first = time.perf_counter()
    # One mock token. The numbers are local overhead, not API latency.
    _ = text
    done = time.perf_counter()
    return TimingResult(
        model=model,
        ttft_ms=(first - started) * 1000,
        total_ms=(done - started) * 1000,
        chars=len(text),
        dry_run=True,
    )


def live_result(
    model: str,
    prompt: str,
    *,
    api_key: str,
    base_url: str,
    timeout: float,
    opener=None,
) -> TimingResult:
    client = GrokClient(
        model,
        api_key,
        base_url=base_url,
        temperature=0.2,
        max_tokens=120,
        timeout=timeout,
        opener=opener or urllib.request.urlopen,
    )
    messages = [
        {
            "role": "system",
            "content": "You are a concise meeting assistant. Answer in one or two sentences.",
        },
        {"role": "user", "content": prompt},
    ]
    started = time.perf_counter()
    ttft = None
    chars = 0
    try:
        for token in client.stream_chat(messages):
            if ttft is None:
                ttft = (time.perf_counter() - started) * 1000
            chars += len(token)
    except LlmError as exc:
        return TimingResult(
            model=model,
            ttft_ms=ttft,
            total_ms=(time.perf_counter() - started) * 1000,
            chars=chars,
            dry_run=False,
            error=str(exc),
        )
    total = (time.perf_counter() - started) * 1000
    error = None if ttft is not None else "The stream returned no text."
    return TimingResult(
        model=model,
        ttft_ms=ttft,
        total_ms=total,
        chars=chars,
        dry_run=False,
        error=error,
    )


def run_models(
    models: list[str],
    *,
    api_key: str | None = None,
    base_url: str = "https://api.x.ai/v1",
    prompt: str = DEFAULT_PROMPT,
    dry_run: bool | None = None,
    timeout: float = 30.0,
    opener=None,
) -> list[TimingResult]:
    key = (api_key if api_key is not None else os.environ.get("XAI_API_KEY", "")).strip()
    use_mock = (not key) if dry_run is None else dry_run
    results = []
    for model in models:
        if use_mock:
            results.append(mock_result(model, prompt))
        else:
            results.append(
                live_result(
                    model,
                    prompt,
                    api_key=key,
                    base_url=base_url,
                    timeout=timeout,
                    opener=opener,
                )
            )
    return results


def format_report(results: list[TimingResult], *, mocked: bool) -> str:
    mode = "dry-run (no request sent)" if mocked else "live"
    header = f"{'model':<36} {'ttft_ms':>10} {'total_ms':>10} {'chars':>8}  note"
    lines = [f"mode: {mode}", header, "-" * len(header)]
    for row in results:
        ttft = "-" if row.ttft_ms is None else f"{row.ttft_ms:.1f}"
        total = "-" if row.total_ms is None else f"{row.total_ms:.1f}"
        note = row.error or ("mock" if row.dry_run else "ok")
        lines.append(f"{row.model:<36} {ttft:>10} {total:>10} {row.chars:>8}  {note}")
    if mocked:
        lines.append(
            "Dry-run times are local overhead only. Set XAI_API_KEY and omit --dry-run "
            "to measure grok-4.20-non-reasoning against grok-4.7."
        )
    elif len(results) >= 2 and all(row.ttft_ms is not None and not row.error for row in results[:2]):
        first, second = results[0], results[1]
        delta = (second.ttft_ms or 0) - (first.ttft_ms or 0)
        lines.append(
            f"Time to first token: {second.model} minus {first.model} = {delta:+.1f} ms."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Models to time, in order. Default: grok-4.20-non-reasoning grok-4.7",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--base-url", default="https://api.x.ai/v1")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not call the API, even if XAI_API_KEY is set.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON array after the table.",
    )
    args = parser.parse_args(argv)
    key = os.environ.get("XAI_API_KEY", "").strip()
    mocked = args.dry_run or not key
    if not args.dry_run and not key:
        print(
            "XAI_API_KEY is not set. Running in dry-run/mock mode. No request will be sent.",
            file=sys.stderr,
        )
    elif args.dry_run:
        print("Dry-run requested. No request will be sent.", file=sys.stderr)
    else:
        print("Using XAI_API_KEY from the environment. The key is not printed.", file=sys.stderr)

    results = run_models(
        list(args.models),
        api_key=key,
        base_url=args.base_url,
        prompt=args.prompt,
        dry_run=True if args.dry_run else None,
        timeout=args.timeout,
    )
    print(format_report(results, mocked=mocked))
    if args.json:
        print(json.dumps([asdict(row) for row in results], indent=2))
    if any(row.error for row in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
