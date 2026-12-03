# Tests

Regression tests for the `pedro ask` and `pedro research` CLI pipelines.

## Stack

- **pytest** — test runner
- **responses** — mock for `requests.post` (Ollama embed endpoint)
- `unittest.mock.patch` — mock for `ollama.Client.chat`
- `chromadb.EphemeralClient` — in-memory vector DB, pre-seeded with fake chunks

No real Ollama instance or PDF files are needed.

## Setup

```bash
make install              # uv sync --extra dev
make install UV_FLAGS=--system-certs   # behind a TLS-inspecting proxy
```

## Linting

```bash
make lint
```

## Run

```bash
make test     # quick run
make cov      # with coverage (pytest-cov), missing lines shown
make check    # lint + tests
```

## Watch mode

Install `pytest-watch`:

```bash
uv pip install pytest-watch --system-certs
```

Then run:

```bash
.venv/bin/ptw tests/ -- -v
```

Reruns tests automatically on any file change.
