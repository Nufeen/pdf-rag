"""Synchronous SSE client for the pedro server. Runs inside worker threads."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

import requests


def _iter_events(response: requests.Response):
    """Yield (kind, text) pairs from an SSE response."""
    kind = "token"
    for raw in response.iter_lines():
        if not raw:
            continue
        line = raw.decode() if isinstance(raw, bytes) else raw
        if line.startswith("event:"):
            kind = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            payload = json.loads(line.removeprefix("data:").strip())
            yield kind, payload.get("text", "")


def stream_ask(
    server_url: str,
    question: str,
    params: dict,
    on_token: Callable[[str], None],
    log_fn: Callable[[str], None],
    check: Callable[[], None],
    debug_fn: Callable[[str], None] | None = None,
) -> None:
    body = {"question": question, **params}
    started = time.perf_counter()
    if debug_fn:
        debug_fn(f"transport: request started | url={server_url}/v1/ask")
    try:
        with requests.post(f"{server_url}/v1/ask", json=body, stream=True, timeout=300) as r:
            if debug_fn:
                debug_fn(
                    "transport: response opened"
                    f" | status={r.status_code}"
                    f" duration_ms={round((time.perf_counter() - started) * 1000, 1)}"
                )
            r.raise_for_status()
            event_count = 0
            token_chars = 0
            for kind, text in _iter_events(r):
                check()
                event_count += 1
                if kind == "token":
                    on_token(text)
                    token_chars += len(text)
                elif kind == "log":
                    log_fn(text)
                elif kind == "debug":
                    if debug_fn:
                        debug_fn(text)
                elif kind == "done":
                    break
        if debug_fn:
            debug_fn(
                "transport: stream finished"
                f" | duration_ms={round((time.perf_counter() - started) * 1000, 1)}"
                f" events={event_count} answer_chars={token_chars}"
            )
    except Exception as exc:
        if debug_fn:
            debug_fn(
                "transport: request failed"
                f" | duration_ms={round((time.perf_counter() - started) * 1000, 1)}"
                f" error={type(exc).__name__}: {exc}"
            )
        raise


def stream_research(
    server_url: str,
    question: str,
    params: dict,
    on_token: Callable[[str], None],
    log_fn: Callable[[str], None],
    check: Callable[[], None],
) -> None:
    body = {"question": question, **params}
    with requests.post(f"{server_url}/v1/research", json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for kind, text in _iter_events(r):
            check()
            if kind == "token":
                on_token(text)
            elif kind == "log":
                log_fn(text)
            elif kind == "done":
                break
