import pytest
import responses

from pdf_rag.tui.stream_client import stream_ask


SERVER = "http://pedro.test"


def _sse(*events: tuple[str, str]) -> str:
    return "".join(f"event: {kind}\ndata: {{\"text\": \"{text}\"}}\n\n" for kind, text in events)


@responses.activate
def test_stream_ask_routes_debug_events_separately():
    responses.add(
        responses.POST,
        f"{SERVER}/v1/ask",
        body=_sse(
            ("debug", "ask: pipeline started"),
            ("log", "Sources:"),
            ("token", "Hello"),
            ("token", " world"),
            ("done", ""),
        ),
        content_type="text/event-stream",
    )
    tokens: list[str] = []
    logs: list[str] = []
    debug: list[str] = []

    stream_ask(
        server_url=SERVER,
        question="Hi",
        params={"debug": True},
        on_token=tokens.append,
        log_fn=logs.append,
        debug_fn=debug.append,
        check=lambda: None,
    )

    assert tokens == ["Hello", " world"]
    assert logs == ["Sources:"]
    assert any("transport: request started" in line for line in debug)
    assert any("response opened" in line and "status=200" in line for line in debug)
    assert any("ask: pipeline started" in line for line in debug)
    assert any("stream finished" in line and "answer_chars=11" in line for line in debug)


@responses.activate
def test_stream_ask_debug_reports_transport_failure():
    responses.add(
        responses.POST,
        f"{SERVER}/v1/ask",
        json={"detail": "unavailable"},
        status=503,
    )
    debug: list[str] = []

    with pytest.raises(Exception):
        stream_ask(
            server_url=SERVER,
            question="Hi",
            params={},
            on_token=lambda _: None,
            log_fn=lambda _: None,
            debug_fn=debug.append,
            check=lambda: None,
        )

    assert any("transport: request failed" in line for line in debug)
    assert any("503" in line for line in debug)
