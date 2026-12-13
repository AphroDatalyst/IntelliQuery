# IntelliQuery

[![CI](https://github.com/AphroDatalyst/IntelliQuery/actions/workflows/ci.yml/badge.svg)](https://github.com/AphroDatalyst/IntelliQuery/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

Chat with your PDFs, and see exactly where every answer came from.

IntelliQuery is a self-hosted RAG service. Upload manuals, reports or papers; ask a
question; get an answer where each sentence links to the page region it was taken from.
Tables and figures are indexed too, not just the text. If the documents don't contain
the answer, it tells you instead of making one up.

<!-- Add docs/assets/demo.gif, then uncomment:
![Asking a question and opening a citation](docs/assets/demo.gif)
-->

## Why I built this

Most RAG demos I tried had the same problem: the answer sounds confident and you have
no quick way to check it. I wanted something I'd actually trust on a 300-page equipment
manual, which meant three things:

- every sentence has to point to a source, and sentences that don't are removed;
- a second model pass checks those sources really say what the answer claims;
- tables and diagrams, where the important numbers usually are, have to be searchable.

## Features

- **Cited answers.** Click a citation and the page opens with the quoted region
  outlined.
- **Answer checking.** Each answer is marked *Verified*, *Unverified* or *Not in the
  documents*.
- **Multimodal ingestion.** Layout-aware PDF parsing (Docling); tables are kept as
  Markdown, figures are described by a vision model so you can search for what they
  show.
- **Hybrid search.** pgvector similarity plus PostgreSQL full-text search, merged with
  reciprocal rank fusion, with an optional cross-encoder reranker.
- **Follow-up questions** that are rewritten with the conversation's context before
  searching.
- **Any OpenAI-compatible model.** Works with Ollama, vLLM, or hosted APIs, whichever
  you configure.
- **Evaluation gates.** A bundled question set scores retrieval and answers (hit rate,
  MRR, citation precision, fact recall, correct refusals), and CI fails when quality
  drops.
- **Tracing.** OpenTelemetry spans for each step (rewrite, search, rerank, generate,
  verify) with token counts and timings.
- **One database.** Documents, chunks, vectors, the full-text index and the job queue
  all live in PostgreSQL, so there's no separate vector store or message broker to run.

## Quick start

You need Docker.

```bash
cp .env.example .env        # set INTELLIQUERY_CHAT_MODEL and the embedding endpoint
docker compose up --build -d
curl http://localhost:8000/readyz
```

Then open http://localhost:8000. The API docs are at http://localhost:8000/docs.

Compose starts PostgreSQL with pgvector, runs the migrations, and starts the API, the
web UI and an ingestion worker.

> **Note:** there are no user accounts yet; every request acts as a single built-in user.
> Compose only listens on `127.0.0.1`. Don't expose it to the internet.

### Using the web UI

1. Create a collection and drop some PDFs in. Each one shows its progress and becomes
   searchable when it's ready.
2. Ask a question. (Without `INTELLIQUERY_CHAT_MODEL` set you can still manage
   documents; the UI will tell you what's missing.)
3. Click a citation number to see the source page with the cited region outlined.

You can rate answers with thumbs up or down; the ratings are stored with the answer.

### From the command line

Ingestion needs an embedding model that returns 1024-dimensional vectors. With
[Ollama](https://ollama.com) running locally:

```bash
ollama pull bge-m3
uv sync --extra ingest
uv run alembic upgrade head
uv run intelliquery ingest path/to/manual.pdf --collection manuals
uv run intelliquery worker --drain
uv run intelliquery ask "What is the upper alarm limit?" --collection manuals
```

Add `--conversation <id>` to ask a follow-up. Set `INTELLIQUERY_VISION_MODEL` to a
vision-capable model if you want figures described; without one, figures are indexed
by their caption only. For a hosted provider, point the `*_BASE_URL` settings at it and
set the API key.

## How it works

```mermaid
flowchart LR
    Q[Question] --> RW[Rewrite follow-up]
    RW --> D[Vector search]
    RW --> K[Keyword search]
    D --> F[Rank fusion]
    K --> F
    F --> RR[Rerank]
    RR --> G[Generate with citations]
    G --> V[Verify claims]
    V --> A[Answer]
    RR -->|nothing relevant| N[Not in the documents]
    V -->|nothing supported| N
```

The model has to end each sentence with the numbers of the sources it used. Citations
pointing to sources it wasn't given are thrown away, and so is any sentence left without
one. A verification pass then checks each sentence against its sources. If that pass
fails to run, the answer is shown as *Unverified* rather than silently trusted.

[docs/architecture.md](docs/architecture.md) covers the ingestion pipeline, the data
model and the design decisions in more detail.

## API

The web UI uses the same JSON API you can call directly:

| Endpoint | What it does |
|---|---|
| `GET /api/info` | Version and configured models |
| `GET`, `POST /api/collections` · `DELETE /api/collections/{id}` | Collections |
| `GET`, `POST /api/collections/{id}/documents` | List documents; upload a PDF (multipart field `file`) |
| `GET`, `DELETE /api/documents/{id}` | Ingestion status; delete a document and everything derived from it |
| `POST /api/collections/{id}/ask` | Ask a question (`conversation_id` for a follow-up) |
| `GET /api/collections/{id}/conversations` | Conversations in a collection |
| `GET`, `DELETE /api/conversations/{id}` | A conversation with its answers and citations |
| `PUT`, `DELETE /api/messages/{id}/feedback` | Rate an answer |
| `GET /api/documents/{id}/pages/{n}/image` · `GET /api/chunks/{id}/image` | Page renders and figure/table crops |

```bash
curl -X POST http://localhost:8000/api/collections/$COLLECTION/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the upper alarm limit?"}'
```

## Development

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and, for the UI, Node.js 22+.

```bash
uv sync
docker compose up -d postgres
uv run alembic upgrade head
uv run uvicorn intelliquery.api.app:create_app --factory --reload

# in another terminal
cd web && npm ci && npm run dev    # proxies /api to port 8000
```

| Task | Command |
|---|---|
| Lint and type-check | `make lint` |
| Evaluation gate (offline) | `make eval` |
| Build and test the UI | `make web` |
| Unit tests | `uv run pytest` |
| Integration tests too | set `INTELLIQUERY_DATABASE_URL`, then `uv run pytest` |
| New migration | `make revision m="describe change"` |

All settings are environment variables prefixed with `INTELLIQUERY_`; see
[.env.example](.env.example).

CI runs lint and strict type checks, applies the migrations to a real Postgres +
pgvector (and checks they roll back cleanly), runs the tests and the evaluation gate,
builds the UI and the container images, and publishes the image to GHCR on pushes to `main`.

### Evaluation

```bash
uv run intelliquery eval evals/handbook --offline   # retrieval gate, no models needed (CI)
uv run intelliquery eval evals/handbook             # full run with the configured models
```

A run indexes a bundled corpus through the real ingestion code, asks 26 questions
(including 6 the documents cannot answer), and scores retrieval (hit rate, recall, MRR)
and answers (answer rate, correct abstention, citation precision, fact recall). It exits
non-zero when a score falls below its gate in
[evals/handbook/gates.toml](evals/handbook/gates.toml), and records each run with its
commit in the `eval_runs` table. CI runs the offline gate on every change and publishes
the report in the job summary. See [docs/evaluation.md](docs/evaluation.md).

## Observability

Logs are JSON in containers, with the request id and trace id on every line. Set
`INTELLIQUERY_OTLP_ENDPOINT` to any OTLP/HTTP collector (Jaeger, Tempo, Honeycomb, ...)
to export traces. Every answer also returns its trace id in `X-Trace-ID` along with
per-step timings. Health checks are at `/healthz` and `/readyz`.

## Limitations

- PDF only for now.
- No accounts or auth yet.
- The embedding size is fixed at 1024 dimensions; switching models means a migration
  and a re-embed.
- Answer quality depends a lot on the chat model you plug in.

## Roadmap

- [ ] Accounts and sign-in
- [ ] Cloud deployment (Terraform)

## License

[Apache 2.0](LICENSE)
