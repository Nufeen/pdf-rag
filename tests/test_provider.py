import pdf_rag.provider as provider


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
