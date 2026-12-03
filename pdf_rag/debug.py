"""Lightweight, callback-based diagnostics for pipeline steps.

Debug output is deliberately separate from user-facing status messages:
callers can render it, persist it, or ignore it without changing the RAG
pipeline. Payloads contain metadata (sizes, timings, model names), never
full prompts, document chunks, embeddings, or credentials.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

DebugFn = Callable[[str], None]


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        text = f"{value:.3f}"
    elif isinstance(value, (list, tuple, set)):
        text = ",".join(str(item) for item in value)
    else:
        text = str(value)
    return text.replace("\r", "\\r").replace("\n", "\\n")


class DebugTrace:
    """Emit human-readable debug lines and time individual pipeline stages."""

    def __init__(
        self,
        emit: DebugFn | None = None,
        *,
        scope: str = "debug",
        request_id: str | None = None,
    ) -> None:
        self._emit = emit if callable(emit) else None
        self.scope = scope
        self.request_id = request_id
        self.started_at = time.perf_counter()
        self.step_count = 0

    @property
    def enabled(self) -> bool:
        return self._emit is not None

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started_at) * 1000

    def log(self, message: str, **fields: Any) -> None:
        """Emit one debug line. Debug callbacks must never break the pipeline."""
        if self._emit is None:
            return
        self.step_count += 1
        prefix = self.scope
        if self.request_id:
            prefix += f" request={self.request_id}"
        details = " ".join(
            f"{key}={_format_value(value)}"
            for key, value in fields.items()
            if value is not None
        )
        line = f"{prefix}: {message}"
        if details:
            line += f" | {details}"
        try:
            self._emit(line)
        except Exception:
            # Diagnostics are best-effort (e.g. a TUI may be closing).
            pass

    @contextmanager
    def span(self, message: str, **fields: Any) -> Iterator[None]:
        """Log the start, duration, and failure of a pipeline stage."""
        if self._emit is None:
            yield
            return

        self.log(f"{message} started", **fields)
        started_at = time.perf_counter()
        try:
            yield
        except BaseException as exc:
            duration_ms = (time.perf_counter() - started_at) * 1000
            self.log(
                f"{message} failed",
                duration_ms=round(duration_ms, 1),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        else:
            duration_ms = (time.perf_counter() - started_at) * 1000
            self.log(f"{message} finished", duration_ms=round(duration_ms, 1))
