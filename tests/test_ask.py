from unittest.mock import patch

from click.testing import CliRunner

from pdf_rag.cli import cli
from tests.conftest import OLLAMA_URL


def run_ask(args, seeded_col):
    runner = CliRunner()
    with patch("chromadb.PersistentClient") as mock_chroma:
        mock_chroma.return_value.get_or_create_collection.return_value = seeded_col
        return runner.invoke(cli, ["ask"] + args + ["--ollama-url", OLLAMA_URL])


def test_ask_basic(seeded_collection, mock_embed, mock_ollama_chat):
    result = run_ask(["What is entropy?"], seeded_collection)
    assert result.exit_code == 0
    assert "Response from" in result.output


def test_ask_shows_sources(seeded_collection, mock_embed, mock_ollama_chat):
    result = run_ask(["What is entropy?"], seeded_collection)
    assert result.exit_code == 0
    assert "book.pdf" in result.output


def test_ask_no_sources(seeded_collection, mock_embed, mock_ollama_chat):
    result = run_ask(["What is entropy?", "--no-sources"], seeded_collection)
    assert result.exit_code == 0
    assert "book.pdf" not in result.output


def test_ask_debug_off_by_default(seeded_collection, mock_embed, mock_ollama_chat):
    result = run_ask(["What is entropy?"], seeded_collection)
    assert result.exit_code == 0
    assert "[debug]" not in result.output


def test_ask_debug_traces_pipeline_steps(seeded_collection, mock_embed, mock_ollama_chat):
    result = run_ask(["What is entropy?", "--debug"], seeded_collection)
    assert result.exit_code == 0
    assert "[debug]" in result.output
    for stage in (
        "pipeline started",
        "open collection",
        "query started",
        "embedding request",
        "embedding finished",
        "vector search finished",
        "chunk materialization finished",
        "chunk diagnostics finished",
        "query finished",
        "retrieved chunk",
        "prompt prepared",
        "chat request started",
        "first token received",
        "answer completed",
        "pipeline finished",
    ):
        assert stage in result.output
    # Diagnostics contain metadata, not document contents or full prompts.
    assert "Entropy is a measure of disorder" not in result.output
    assert "Context excerpts:" not in result.output
    assert "collection count" not in result.output


def test_ask_can_use_warm_server():
    calls = {}

    def fake_stream_ask(
        server_url, question, params, on_token, log_fn, check, debug_fn=None
    ):
        calls.update(
            server_url=server_url,
            question=question,
            params=params,
            debug_fn=debug_fn,
        )
        on_token("Server answer")
        if debug_fn:
            debug_fn("transport: test")

    with (
        patch("pdf_rag.tui.stream_client.stream_ask", fake_stream_ask),
        patch("pdf_rag.cli.run_ask") as local_ask,
    ):
        result = CliRunner().invoke(
            cli,
            [
                "ask",
                "What is entropy?",
                "--server-url",
                "http://pedro.test/",
                "--model",
                "test-model",
                "--embed-model",
                "test-embed",
                "--top-k",
                "3",
                "--no-sources",
                "--debug",
            ],
        )

    assert result.exit_code == 0
    local_ask.assert_not_called()
    assert calls["server_url"] == "http://pedro.test"
    assert calls["question"] == "What is entropy?"
    assert calls["params"] == {
        "llm_model": "test-model",
        "embed_model": "test-embed",
        "top_k": 3,
        "show_sources": False,
        "debug": True,
    }
    assert calls["debug_fn"] is not None
    assert "Server answer" in result.output
    assert "[debug] transport: test" in result.output
