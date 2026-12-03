import pytest
import responses

import pdf_rag.provider as provider

OPENAI_URL = "http://openai.test/v1"


@pytest.fixture()
def openai_cfg(monkeypatch):
    monkeypatch.setattr(provider, "OPENAI_BASE_URL", OPENAI_URL)
    monkeypatch.setattr(provider, "OPENAI_API_KEY", "placeholder-key")


def test_iter_stream_skips_empty_choices_chunks():
    """Some OpenAI-compatible servers emit usage-only chunks with empty choices."""
    lines = [
        b'data: {"choices":[{"delta":{"content":"Hello"}}]}',
        b"",
        b'data: {"choices":[]}',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        b"data: [DONE]",
    ]

    class FakeResp:
        @staticmethod
        def iter_lines():
            yield from lines

    parts = list(provider._OpenAIClient._iter_stream(FakeResp()))
    assert parts == [{"message": {"content": "Hello"}}]


def test_iter_stream_ignores_non_data_lines_and_stops_at_done():
    class FakeResp:
        @staticmethod
        def iter_lines():
            yield ": keep-alive"
            yield 'data: {"choices":[{"delta":{"content":"a"}}]}'  # str, not bytes
            yield "data: [DONE]"
            yield 'data: {"choices":[{"delta":{"content":"never"}}]}'

    assert list(provider._OpenAIClient._iter_stream(FakeResp())) == [{"message": {"content": "a"}}]


# ── targets / dispatch ────────────────────────────────────────────────────────


def test_make_client_dispatches_on_provider_type(monkeypatch, openai_cfg):
    assert isinstance(provider.make_client("http://o:1"), provider._OllamaClient)
    monkeypatch.setattr(provider, "PROVIDER_TYPE", "openai")
    assert isinstance(provider.make_client("http://o:1"), provider._OpenAIClient)


def test_targets_reflect_providers_independently(monkeypatch, openai_cfg):
    monkeypatch.setattr(provider, "PROVIDER_TYPE", "openai")  # chat: openai, embed: ollama
    assert provider.chat_target("http://o:1") == ("openai", OPENAI_URL)
    assert provider.embed_target("http://o:1") == ("ollama", "http://o:1")
    assert provider.embed_base_url("http://o:1") == "http://o:1"
    monkeypatch.setattr(provider, "EMBED_PROVIDER", "openai")
    assert provider.embed_base_url("http://o:1") == OPENAI_URL


# ── OpenAI chat ───────────────────────────────────────────────────────────────


@responses.activate
def test_openai_chat_non_stream(openai_cfg):
    responses.post(
        f"{OPENAI_URL}/chat/completions",
        json={"choices": [{"message": {"content": "hi"}}]},
    )
    client = provider._OpenAIClient(OPENAI_URL + "/", "placeholder-key")
    out = client.chat("m", [{"role": "user", "content": "x"}])
    assert out == {"message": {"content": "hi"}}
    req = responses.calls[0].request
    assert req.headers["Authorization"] == "Bearer placeholder-key"


@responses.activate
def test_openai_chat_stream(openai_cfg):
    body = (
        'data: {"choices":[{"delta":{"content":"He"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    responses.post(f"{OPENAI_URL}/chat/completions", body=body)
    client = provider._OpenAIClient(OPENAI_URL, "k")
    parts = list(client.chat("m", [], stream=True))
    assert "".join(p["message"]["content"] for p in parts) == "Hello"


@responses.activate
def test_openai_chat_http_error_raises(openai_cfg):
    responses.post(f"{OPENAI_URL}/chat/completions", status=500)
    with pytest.raises(Exception):
        provider._OpenAIClient(OPENAI_URL, "k").chat("m", [])


# ── Ollama embeddings ─────────────────────────────────────────────────────────


@responses.activate
def test_ollama_embed_batches_requests():
    responses.post("http://o:1/api/embed", json={"embeddings": [[1.0], [2.0]]})
    out = provider.embed(["a", "b", "c", "d"], "m", "http://o:1", batch_size=2)
    assert len(responses.calls) == 2
    assert out == [[1.0], [2.0], [1.0], [2.0]]


@responses.activate
def test_ollama_embed_404_gives_helpful_error():
    responses.post("http://o:1/api/embed", json={"error": "model not found"}, status=404)
    with pytest.raises(RuntimeError, match=r"model not found.*pulled"):
        provider.embed(["a"], "missing-model", "http://o:1")


@responses.activate
def test_ollama_embed_404_with_non_json_body():
    responses.post("http://o:1/api/embed", body="plain text", status=404)
    with pytest.raises(RuntimeError, match="plain text"):
        provider.embed(["a"], "m", "http://o:1")


# ── OpenAI embeddings: response shape tolerance ───────────────────────────────


@pytest.fixture()
def openai_embed(monkeypatch, openai_cfg):
    monkeypatch.setattr(provider, "EMBED_PROVIDER", "openai")


@responses.activate
def test_openai_embed_standard_shape_sorted_by_index(openai_embed):
    responses.post(
        f"{OPENAI_URL}/embeddings",
        json={
            "data": [
                {"index": 1, "embedding": [2.0]},
                {"index": 0, "embedding": [1.0]},
            ]
        },
    )
    assert provider.embed(["a", "b"], "m") == [[1.0], [2.0]]


@responses.activate
def test_openai_embed_bare_list_of_dicts(openai_embed):
    responses.post(
        f"{OPENAI_URL}/embeddings",
        json=[{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}],
    )
    assert provider.embed(["a", "b"], "m") == [[1.0], [2.0]]


@responses.activate
def test_openai_embed_bare_vectors_and_extra_nesting(openai_embed):
    responses.post(f"{OPENAI_URL}/embeddings", json=[[[1.0, 2.0]], [3.0, 4.0]])
    assert provider.embed(["a", "b"], "m") == [[1.0, 2.0], [3.0, 4.0]]


@responses.activate
def test_openai_embed_embeddings_key(openai_embed):
    responses.post(f"{OPENAI_URL}/embeddings", json={"embeddings": [[1.0], [2.0]]})
    assert provider.embed(["a", "b"], "m") == [[1.0], [2.0]]


@responses.activate
def test_openai_embed_unknown_shape_raises(openai_embed):
    responses.post(f"{OPENAI_URL}/embeddings", json={"weird": 1})
    with pytest.raises(ValueError, match="Unrecognised"):
        provider.embed(["a"], "m")


@responses.activate
def test_openai_embed_batches_and_sends_auth(openai_embed):
    responses.post(f"{OPENAI_URL}/embeddings", json={"data": [{"index": 0, "embedding": [1.0]}]})
    out = provider.embed(["a", "b"], "m", batch_size=1)
    assert out == [[1.0], [1.0]]
    assert len(responses.calls) == 2
    assert responses.calls[0].request.headers["Authorization"] == "Bearer placeholder-key"
