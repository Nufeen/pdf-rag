from collections import defaultdict
from collections.abc import Callable

import chromadb
import click
from chromadb import Collection

from .config import (
    COLLECTION_NAME,
    DB_PATH,
    EMBED_MODEL,
    FAST_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    RESEARCH_DEPTH,
    RESEARCH_N_SUBQUESTIONS,
    SEARCH_LANGUAGES,
    TOP_K,
    TRANSLATE_MODEL,
)
from .context_manager import SessionContext
from .debug import DebugFn, DebugTrace
from .llm import generate_answer, load_prompt
from .provider import make_client
from .retriever import query


def _open_collection(db_path: str = DB_PATH) -> Collection:
    client = chromadb.PersistentClient(path=db_path)
    return client.get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _parse_questions(text: str) -> list[str]:
    questions = []
    for line in text.splitlines():
        for part in line.split("?"):
            part = part.strip()
            if part:
                questions.append(part + "?")
    return questions


def plan_subquestions(
    question: str, n: int, client, model: str, covered: list[str] | None = None
) -> list[str]:
    covered_text = "\n".join(f"- {q}" for q in covered) if covered else "(none)"
    prompt = load_prompt("plan_subquestions", n=str(n), question=question, covered=covered_text)
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
    )
    lines = [
        line.strip() for line in response["message"]["content"].strip().splitlines() if line.strip()
    ]
    return lines[:n]


def reflect(question: str, answer: str, client, model: str) -> list[str] | None:
    prompt = load_prompt("reflect", question=question, answer=answer)
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
    )
    content = response["message"]["content"].strip()
    if content.upper().startswith("SUFFICIENT"):
        return None
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    return lines if lines else None


def _stream_response(
    response,
    on_token: Callable[[str], None] | None = None,
) -> str:
    """Stream response tokens and return full content."""
    _emit = on_token if on_token is not None else lambda t: print(t, end="", flush=True)
    full = ""
    for part in response:
        token = part["message"]["content"]
        _emit(token)
        full += token
    if on_token is None:
        print()
    return full


def synthesize(
    question: str,
    findings: list[dict],
    client,
    model: str,
    base_url: str,
    stream: bool = True,
    on_token: Callable[[str], None] | None = None,
) -> str:
    parts = []
    for i, f in enumerate(findings, 1):
        parts.append(f"[Finding {i} — sub-question: {f['subquestion']}]\n{f['answer']}")
    context = "\n\n---\n\n".join(parts)
    prompt = load_prompt("synthesize", question=question, context=context)

    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            stream=stream,
        )
        if stream:
            return _stream_response(response, on_token)
        else:
            return response["message"]["content"]
    except Exception as e:
        if "connection" in str(e).lower() or "refused" in str(e).lower():
            raise SystemExit(
                f"Cannot reach LLM provider at {base_url}. Check your provider settings."
            ) from e
        raise


def translate_question(text: str, lang: str, client, model: str) -> str:
    prompt = load_prompt("translate_question", text=text, lang=lang)
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
    )
    return response["message"]["content"].strip()


def retrieve_multilingual(
    question: str,
    collection: Collection,
    embed_model: str,
    base_url: str,
    top_k: int,
    languages: list[str],
    translate_model: str,
    client,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict]:
    chunks = query(question, collection, embed_model, base_url, top_k)
    if not languages:
        return chunks
    seen = {(c["source_file"], c["page_num"], c["text"][:40]) for c in chunks}
    for lang in languages:
        translated = translate_question(question, lang, client, translate_model)
        if log_fn:
            log_fn(f"  [dim](→ {lang}: {translated})[/dim]")
        for c in query(translated, collection, embed_model, base_url, top_k):
            key = (c["source_file"], c["page_num"], c["text"][:40])
            if key not in seen:
                chunks.append(c)
                seen.add(key)
    return chunks


def _step(msg: str) -> None:
    click.echo(click.style(f"\n🪅 {msg}", fg="yellow", bold=True))


def _subq(i: int, total: int, text: str) -> None:
    prefix = click.style(f"  [{i}/{total}]", fg="cyan", bold=True)
    click.echo(f"{prefix} {click.style(text, fg='cyan')}")


def _info(msg: str) -> None:
    click.echo(click.style(f"  {msg}", fg="bright_black"))


def _ok(msg: str) -> None:
    click.echo(click.style(f"  ✓ {msg}", fg="green"))


def research(
    question: str,
    db_path: str = DB_PATH,
    base_url: str = OLLAMA_BASE_URL,
    llm_model: str = LLM_MODEL,
    fast_model: str = FAST_MODEL,
    embed_model: str = EMBED_MODEL,
    depth: int = RESEARCH_DEPTH,
    n_subquestions: int = RESEARCH_N_SUBQUESTIONS,
    top_k: int = TOP_K,
    languages: list[str] = SEARCH_LANGUAGES,
    translate_model: str = TRANSLATE_MODEL,
    log_fn: Callable[[str], None] | None = None,
    on_token: Callable[[str], None] | None = None,
    check: Callable[[], None] | None = None,
    session_ctx: SessionContext | None = None,
) -> None:
    _check = check or (lambda: None)
    step = (lambda msg: log_fn(f"\n🪅 {msg}")) if log_fn else _step
    info = (lambda msg: log_fn(f"  {msg}")) if log_fn else _info
    dim = (lambda msg: log_fn(f"  [dim]{msg}[/dim]")) if log_fn else _info
    ok = (lambda msg: log_fn(f"  ✓ {msg}")) if log_fn else _ok
    subq = (lambda i, total, text: log_fn(f"  [{i}/{total}] {text}")) if log_fn else _subq

    collection = _open_collection(db_path)
    client = make_client(base_url)
    all_findings: list[dict] = []
    answer_finalized = False

    for iteration in range(depth):
        _check()
        if iteration == 0:
            user_questions = _parse_questions(question)
            n_model = max(0, n_subquestions - len(user_questions))
            step(f"Planning sub-questions (user: {len(user_questions)}, model: {n_model})...")
            model_questions = (
                plan_subquestions(question, n_model, client, fast_model, covered=user_questions)
                if n_model > 0
                else []
            )
            subquestions = user_questions + model_questions
            for i, sq in enumerate(subquestions, 1):
                info(f"{i}. {sq}")
        else:
            step(f"Reflecting (pass {iteration}/{depth - 1})...")
            current_answer = synthesize(
                question, all_findings, client, fast_model, base_url, stream=False
            )
            _check()
            followups = reflect(question, current_answer, client, fast_model)
            if followups is None:
                ok("Answer is sufficient.")
                step("Final answer:\n")
                final_answer = synthesize(
                    question,
                    all_findings,
                    client,
                    llm_model,
                    base_url,
                    stream=True,
                    on_token=on_token,
                )
                if session_ctx:
                    session_ctx.update(question, final_answer, client=client, model=llm_model)
                answer_finalized = True
                break
            info(f"→ {len(followups)} follow-up sub-question(s) identified:")
            for i, sq in enumerate(followups, 1):
                info(f"  {i}. {sq}")
            subquestions = followups

        step(f"Executing {len(subquestions)} sub-question(s)...")
        for i, sq in enumerate(subquestions, 1):
            _check()
            subq(i, len(subquestions), sq)
            chunks = retrieve_multilingual(
                question=sq,
                collection=collection,
                embed_model=embed_model,
                base_url=base_url,
                top_k=top_k,
                languages=languages,
                translate_model=translate_model,
                client=client,
                log_fn=log_fn,
            )
            _check()
            if not chunks:
                info("(no relevant content found)")
                continue
            sources = sorted({c["source_file"] for c in chunks})
            info(f"retrieved {len(chunks)} chunks from {len(sources)} source(s):")
            for i, src in enumerate(sources, 1):
                dim(f"{i}. {src}")
            answer = generate_answer(
                question=sq,
                chunks=chunks,
                base_url=base_url,
                llm_model=fast_model,
                stream=False,
            )
            _check()
            all_findings.append({"subquestion": sq, "answer": answer, "chunks": chunks})

    if not answer_finalized:
        step("Synthesizing final answer...\n")
        final_answer = synthesize(
            question, all_findings, client, llm_model, base_url, stream=True, on_token=on_token
        )
        if session_ctx:
            session_ctx.update(question, final_answer, client=client, model=llm_model)

    pages_by_file: dict[str, set[int]] = defaultdict(set)
    for finding in all_findings:
        for chunk in finding["chunks"]:
            pages_by_file[chunk["source_file"]].add(chunk["page_num"])

    if pages_by_file:
        step("Sources:")
        for filename in sorted(pages_by_file):
            pages = ", ".join(str(p) for p in sorted(pages_by_file[filename]))
            info(f"{filename} — pages {pages}")


def run_ask(
    question: str,
    db_path: str = DB_PATH,
    base_url: str = OLLAMA_BASE_URL,
    llm_model: str = LLM_MODEL,
    embed_model: str = EMBED_MODEL,
    top_k: int = TOP_K,
    log_fn: Callable[[str], None] | None = None,
    on_token: Callable[[str], None] | None = None,
    show_sources: bool = True,
    session_ctx: SessionContext | None = None,
    debug_fn: DebugFn | None = None,
) -> str:
    """Run the ask pipeline. Returns the full answer string, or '' if no chunks found."""
    _info_fn = (lambda msg: log_fn(f"  {msg}")) if log_fn else _info
    _step_fn = (lambda msg: log_fn(f"\n🪅 {msg}")) if log_fn else _step
    trace = DebugTrace(debug_fn, scope="ask")

    trace.log(
        "pipeline started",
        question_chars=len(question),
        llm_model=llm_model,
        embed_model=embed_model,
        top_k=top_k,
        show_sources=show_sources,
        session_context_chars=len(session_ctx.summary) if session_ctx else 0,
        session_turns=session_ctx.turn_count if session_ctx else 0,
    )

    with trace.span("open collection", db_path=db_path, collection=COLLECTION_NAME):
        collection = _open_collection(db_path)

    with trace.span("retrieval", top_k=top_k, embed_model=embed_model):
        chunks = query(
            question,
            collection,
            embed_model,
            base_url,
            top_k,
            debug_fn=debug_fn,
        )
    if not chunks:
        trace.log(
            "pipeline finished",
            outcome="no_chunks",
            total_duration_ms=round(trace.elapsed_ms, 1),
        )
        _info_fn("No relevant content found. Have you indexed your PDF folder?")
        return ""

    if trace.enabled:
        scores = [chunk["score"] for chunk in chunks]
        trace.log(
            "retrieval summary",
            chunks=len(chunks),
            sources=sorted({chunk["source_file"] for chunk in chunks}),
            best_score=round(max(scores), 4),
            worst_score=round(min(scores), 4),
        )

    if show_sources:
        with trace.span("source display", chunks=len(chunks)):
            _step_fn("Sources:")
            for c in chunks:
                _info_fn(f"{c['source_file']} (page {c['page_num']}, score: {c['score']:.3f})")
            (log_fn or click.echo)("\n")

    with trace.span(
        "answer generation",
        llm_model=llm_model,
        context_chunks=len(chunks),
    ):
        answer = generate_answer(
            question=question,
            chunks=chunks,
            base_url=base_url,
            llm_model=llm_model,
            on_token=on_token,
            session_context=session_ctx.summary if session_ctx else "",
            debug_fn=debug_fn,
        )
    trace.log(
        "answer ready",
        answer_chars=len(answer),
        total_duration_ms=round(trace.elapsed_ms, 1),
    )

    if session_ctx and answer:
        with trace.span("session summary update", model=llm_model):
            session_ctx.update(question, answer, client=make_client(base_url), model=llm_model)
        trace.log(
            "session context updated",
            summary_chars=len(session_ctx.summary),
            turns=session_ctx.turn_count,
        )

    trace.log(
        "pipeline finished",
        outcome="answered",
        answer_chars=len(answer),
        total_duration_ms=round(trace.elapsed_ms, 1),
    )
    return answer
