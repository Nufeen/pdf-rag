import time

from chromadb import Collection

from .config import EMBED_MODEL, OLLAMA_BASE_URL, TOP_K
from .debug import DebugFn, DebugTrace
from .provider import embed, embed_base_url, embed_target


def query(
    question: str,
    collection: Collection,
    embed_model: str = EMBED_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    top_k: int = TOP_K,
    debug_fn: DebugFn | None = None,
) -> list[dict]:
    trace = DebugTrace(debug_fn, scope="retrieval")
    query_started = time.perf_counter()
    provider, target_url = embed_target(base_url)

    trace.log("query started", top_k=top_k)
    trace.log(
        "embedding request",
        provider=provider,
        url=target_url,
        model=embed_model,
        input_chars=len(question),
    )
    embed_started = time.perf_counter()
    try:
        query_embedding = embed([question], embed_model, base_url)[0]
    except Exception as e:
        trace.log(
            "embedding failed",
            duration_ms=round((time.perf_counter() - embed_started) * 1000, 1),
            error=f"{type(e).__name__}: {e}",
        )
        if "connection" in str(e).lower() or "refused" in str(e).lower():
            raise SystemExit(f"Cannot reach embed provider at {embed_base_url(base_url)}. Check your provider settings.\nError: {e}")
        raise
    trace.log(
        "embedding finished",
        duration_ms=round((time.perf_counter() - embed_started) * 1000, 1),
        dimensions=len(query_embedding),
    )

    # Deliberately avoid collection.count() in the query path. It is only a debug
    # nicety and can take many seconds on large Chroma collections.
    trace.log(
        "vector search started",
        collection=getattr(collection, "name", "unknown"),
        top_k=top_k,
    )
    search_started = time.perf_counter()
    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        trace.log(
            "vector search failed",
            duration_ms=round((time.perf_counter() - search_started) * 1000, 1),
            error=f"{type(e).__name__}: {e}",
        )
        raise

    trace.log(
        "vector search finished",
        duration_ms=round((time.perf_counter() - search_started) * 1000, 1),
        results=len(results["documents"][0]) if results.get("documents") else 0,
    )

    result_count = len(results["documents"][0]) if results.get("documents") else 0
    chunks = []
    with trace.span("chunk materialization", result_rows=result_count):
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text": doc,
                "source_file": meta["source_file"],
                "page_num": meta["page_num"],
                "score": 1 - dist,
            })
    trace.log("chunks materialized", chunks=len(chunks))

    if trace.enabled:
        with trace.span("chunk diagnostics", chunks=len(chunks)):
            for rank, chunk in enumerate(chunks, 1):
                trace.log(
                    "retrieved chunk",
                    rank=rank,
                    source_file=chunk["source_file"],
                    page=chunk["page_num"],
                    score=round(chunk["score"], 4),
                    chars=len(chunk["text"]),
                )

    trace.log(
        "query finished",
        total_duration_ms=round((time.perf_counter() - query_started) * 1000, 1),
        chunks=len(chunks),
    )
    return chunks
