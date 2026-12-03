import time
from collections.abc import Callable
from pathlib import Path

from .config import LLM_MODEL, OLLAMA_BASE_URL
from .debug import DebugFn, DebugTrace
from .provider import chat_target, make_client

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _prompt_path(name: str) -> Path:
    user_path = _PROMPTS_DIR / "user_prompts" / f"{name}.txt"
    if user_path.exists():
        return user_path
    return _PROMPTS_DIR / "default" / f"{name}.txt"


def load_prompt(name: str, **kwargs: str) -> str:
    template = _prompt_path(name).read_text().strip()
    return template.format(**kwargs) if kwargs else template


def _load_system_prompt() -> str:
    return load_prompt("answer")


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Excerpt {i} — {chunk['source_file']}, Page {chunk['page_num']}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(
    question: str,
    chunks: list[dict],
    base_url: str = OLLAMA_BASE_URL,
    llm_model: str = LLM_MODEL,
    stream: bool = True,
    on_token: Callable[[str], None] | None = None,
    session_context: str = "",
    system_prompt: str | None = None,
    debug_fn: DebugFn | None = None,
) -> str:
    trace = DebugTrace(debug_fn, scope="llm")

    with trace.span(
        "prompt preparation",
        chunks=len(chunks),
        question_chars=len(question),
        session_context_chars=len(session_context),
    ):
        context = build_context(chunks)
        if session_context:
            context = f"Session context:\n{session_context}\n\n---\n\n{context}"
        user_message = (
            f"Context excerpts:\n\n{context}\n\n---\n\n"
            f"Question: {question}\n\n"
            "Answer (cite sources as [Book: filename, Page: N]):"
        )
        if system_prompt is not None:
            system_prompt_text = system_prompt
            prompt_source = "custom"
        else:
            system_prompt_text = _load_system_prompt()
            prompt_source = str(_prompt_path("answer").relative_to(_PROMPTS_DIR))

    trace.log(
        "prompt prepared",
        context_chars=len(context),
        user_message_chars=len(user_message),
        system_prompt_chars=len(system_prompt_text),
        system_prompt_source=prompt_source,
        sources=sorted({chunk["source_file"] for chunk in chunks}),
    )

    provider, target_url = chat_target(base_url)
    request_started = time.perf_counter()
    trace.log(
        "chat request started",
        provider=provider,
        url=target_url,
        model=llm_model,
        stream=stream,
    )
    try:
        client = make_client(base_url)
        response = client.chat(
            model=llm_model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt_text,
                },
                {"role": "user", "content": user_message},
            ],
            stream=stream,
        )
        if stream:
            trace.log(
                "stream opened",
                duration_ms=round((time.perf_counter() - request_started) * 1000, 1),
            )
            _emit = on_token if on_token is not None else lambda t: print(t, end="", flush=True)
            full = ""
            stream_chunks = 0
            first_token_at: float | None = None
            for part in response:
                token = part["message"]["content"]
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                    trace.log(
                        "first token received",
                        latency_ms=round((first_token_at - request_started) * 1000, 1),
                    )
                _emit(token)
                full += token
                stream_chunks += 1
            elapsed_s = time.perf_counter() - request_started
            if on_token is None:
                print("\n🌵")
            trace.log(
                "answer completed",
                duration_ms=round(elapsed_s * 1000, 1),
                stream_chunks=stream_chunks,
                answer_chars=len(full),
                chunks_per_second=round(stream_chunks / elapsed_s, 2) if elapsed_s > 0 else None,
            )
            return full
        else:
            content = response["message"]["content"]
            trace.log(
                "chat response received",
                duration_ms=round((time.perf_counter() - request_started) * 1000, 1),
                answer_chars=len(content),
            )
            return content
    except Exception as e:
        trace.log(
            "chat request failed",
            duration_ms=round((time.perf_counter() - request_started) * 1000, 1),
            error=f"{type(e).__name__}: {e}",
        )
        if "connection" in str(e).lower() or "refused" in str(e).lower():
            raise SystemExit(
                f"Cannot reach LLM provider at {base_url}. Check your provider settings."
            ) from e
        raise
