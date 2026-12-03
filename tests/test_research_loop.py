"""Unit tests for the research() reflect loop and multilingual retrieval (no Ollama/Chroma)."""

from unittest.mock import MagicMock, patch

import pytest

from pdf_rag import researcher


def chunk(src="book.pdf", page=1, text="some text about entropy"):
    return {"source_file": src, "page_num": page, "text": text, "score": 0.9}


class FakeClient:
    """Non-stream calls pop scripted replies; stream calls yield one token."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, model, messages, stream=False):
        self.calls.append((model, stream))
        if stream:
            return iter([{"message": {"content": f"final from {model}"}}])
        return {"message": {"content": self.replies.pop(0)}}


@pytest.fixture()
def pipeline(monkeypatch):
    """Patch collection, retrieval and per-subquestion answers; returns the handles."""
    handles = MagicMock()
    handles.query.return_value = [chunk()]
    handles.answer.return_value = "sub answer"
    monkeypatch.setattr(researcher, "_open_collection", lambda db_path: object())
    monkeypatch.setattr(researcher, "query", handles.query)
    monkeypatch.setattr(researcher, "generate_answer", handles.answer)
    return handles


def run(client, monkeypatch, **kwargs):
    monkeypatch.setattr(researcher, "make_client", lambda base_url: client)
    logs: list[str] = []
    tokens: list[str] = []
    researcher.research(
        "Q?",
        n_subquestions=1,
        llm_model="big",
        fast_model="small",
        languages=[],
        log_fn=logs.append,
        on_token=tokens.append,
        **kwargs,
    )
    return logs, tokens


def test_sufficient_answer_finalizes_with_quality_model(pipeline, monkeypatch):
    client = FakeClient(["draft answer", "SUFFICIENT"])
    ctx = MagicMock()
    logs, tokens = run(client, monkeypatch, depth=2, session_ctx=ctx)

    assert any("Answer is sufficient" in line for line in logs)
    assert "".join(tokens) == "final from big"
    # draft + reflect use the fast model, final synthesis the quality model
    assert client.calls == [("small", False), ("small", False), ("big", True)]
    pipeline.answer.assert_called_once()
    # Regression: model must be passed as `model=`, not into the base_url slot
    ctx.update.assert_called_once()
    assert ctx.update.call_args.kwargs == {"client": client, "model": "big"}


def test_followups_trigger_second_round_then_synthesis(pipeline, monkeypatch):
    client = FakeClient(["draft answer", "What about X?\nAnd Y?"])
    ctx = MagicMock()
    logs, tokens = run(client, monkeypatch, depth=2, session_ctx=ctx)

    assert any("2 follow-up sub-question(s)" in line for line in logs)
    # one sub-question in round 1 + two follow-ups in round 2
    assert pipeline.answer.call_count == 3
    questions = [c.kwargs["question"] for c in pipeline.answer.call_args_list]
    assert questions == ["Q?", "What about X?", "And Y?"]
    assert any("Synthesizing final answer" in line for line in logs)
    assert "".join(tokens) == "final from big"
    assert ctx.update.call_args.kwargs["model"] == "big"


def test_sources_are_reported_per_file(pipeline, monkeypatch):
    pipeline.query.return_value = [chunk("a.pdf", 3), chunk("a.pdf", 1), chunk("b.pdf", 2)]
    client = FakeClient([])
    logs, _ = run(client, monkeypatch, depth=1)
    assert any("a.pdf — pages 1, 3" in line for line in logs)
    assert any("b.pdf — pages 2" in line for line in logs)


def test_no_chunks_skips_answering(pipeline, monkeypatch):
    pipeline.query.return_value = []
    logs, _ = run(FakeClient([]), monkeypatch, depth=1)
    assert any("no relevant content found" in line for line in logs)
    pipeline.answer.assert_not_called()


def test_check_callback_can_cancel(pipeline, monkeypatch):
    monkeypatch.setattr(researcher, "make_client", lambda base_url: FakeClient([]))

    def cancel():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        researcher.research("Q?", depth=1, languages=[], check=cancel)


# ── retrieve_multilingual ─────────────────────────────────────────────────────


def test_multilingual_adds_translated_hits_and_dedups(monkeypatch):
    original = chunk(text="english hit")
    duplicate = chunk(text="english hit")  # same key as the original → dropped
    translated = chunk("ru.pdf", 5, "russian hit")

    def fake_query(question, *args, **kwargs):
        return [original] if question == "Q?" else [duplicate, translated]

    monkeypatch.setattr(researcher, "query", fake_query)
    client = FakeClient(["  Вопрос?  "])
    logs: list[str] = []
    out = researcher.retrieve_multilingual(
        "Q?", None, "embed", "http://x", 3, ["Russian"], "small", client, log_fn=logs.append
    )
    assert out == [original, translated]
    assert any("Russian: Вопрос?" in line for line in logs)


def test_multilingual_without_languages_makes_no_llm_call(monkeypatch):
    monkeypatch.setattr(researcher, "query", lambda *a, **k: [chunk()])
    client = FakeClient([])
    out = researcher.retrieve_multilingual("Q?", None, "e", "u", 3, [], "m", client)
    assert len(out) == 1 and client.calls == []


# ── small helpers ─────────────────────────────────────────────────────────────


def test_parse_questions_splits_on_question_marks():
    assert researcher._parse_questions("A? B?\nC") == ["A?", "B?", "C?"]


def test_synthesize_translates_connection_error_to_exit():
    class Boom:
        def chat(self, **kwargs):
            raise RuntimeError("Connection refused")

    with pytest.raises(SystemExit, match="Cannot reach LLM provider"):
        researcher.synthesize("Q?", [{"subquestion": "s", "answer": "a"}], Boom(), "m", "http://x")


def test_synthesize_reraises_other_errors():
    class Boom:
        def chat(self, **kwargs):
            raise ValueError("bad")

    with pytest.raises(ValueError):
        researcher.synthesize("Q?", [], Boom(), "m", "http://x")


def test_stream_response_prints_when_no_callback(capsys):
    out = researcher._stream_response(iter([{"message": {"content": "hi"}}]))
    assert out == "hi"
    assert "hi" in capsys.readouterr().out


def test_plan_subquestions_none_covered(monkeypatch):
    client = FakeClient(["1. a\n2. b\n3. c"])
    with patch.object(researcher, "load_prompt", return_value="p") as lp:
        out = researcher.plan_subquestions("Q?", 2, client, "m")
    assert out == ["1. a", "2. b"]
    assert lp.call_args.kwargs["covered"] == "(none)"
