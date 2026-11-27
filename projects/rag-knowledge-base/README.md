# ragkb — question answering over your own documents, with verifiable citations

Drop Markdown or text files in, ask questions, and get answers where **every claim links to
the exact passage it came from**. If the documents do not contain the answer, the system says
so instead of guessing.

![The web UI showing an answer with numbered citations next to the retrieved passages](docs/screenshot.png)

## What it demonstrates

| Area | How it is done here |
| --- | --- |
| RAG pipeline | Markdown-aware chunking with heading trails, embeddings, Postgres + **pgvector** (HNSW) |
| Hybrid search | Vector similarity + Postgres full-text search, merged with **Reciprocal Rank Fusion** |
| Grounding | Claude's native **citations**: retrieved chunks are sent as citable documents, so quotes are real spans, not model-written `[1]` markers |
| Streaming | FastAPI **Server-Sent Events** end to end; the React client parses the stream incrementally |
| Evaluation | Golden dataset, retrieval metrics (hit rate, MRR) that gate CI, deterministic answer checks, optional **LLM-as-judge** with structured output |
| Observability | **OpenTelemetry** spans for ingest, retrieval and generation (token usage, grounding, stop reason) |
| Engineering | Typed Python, 36 tests (unit + integration against real Postgres), Ruff, Docker Compose, GitHub Actions |

## Architecture

```
                 ┌──────────── ingest ────────────┐
 .md / .txt ───▶ │ chunk by heading ─▶ embed ─▶ upsert (idempotent, by content hash)
                 └────────────────────────────────┘
                                                        Postgres 16 + pgvector
 question ─▶ embed ─▶ vector top-N ─┐                   ├─ chunks.embedding  (HNSW, cosine)
          └────────▶ keyword top-N ─┴─▶ RRF ─▶ top-k    └─ chunks.tsv        (GIN, full text)
                                              │
                                              ▼
                     Claude (documents with citations enabled, streamed)
                                              │
              SSE:  sources ─▶ token … token ─▶ final {segments, citations, usage}
```

```
src/ragkb/
  chunking.py     heading-aware splitting, reflow, overlap
  embeddings.py   Embedder protocol: offline hashing embedder, Ollama embedder
  store.py        schema, idempotent upsert, vector and keyword retrievers
  retrieval.py    reciprocal rank fusion, retrieval modes
  generation.py   Claude generator (citations, refusal and error handling), extractive baseline
  service.py      use cases shared by the API, the CLI and the evals
  api.py          FastAPI app, SSE streaming
  evaluation.py   metrics, deterministic checks, LLM judge
  telemetry.py    OpenTelemetry setup
web/              React + TypeScript client (Vite)
evals/            golden dataset and runner
```

## Run it

With Docker (no API key needed; the default generator quotes the best passages verbatim):

```bash
docker compose up --build
docker compose exec api ragkb ingest sample_docs
# UI: http://localhost:5173   API docs: http://localhost:8000/docs
```

To get written answers from Claude, pass a key and switch the generator:

```bash
ANTHROPIC_API_KEY=sk-ant-... RAGKB_GENERATOR=claude docker compose up --build
```

Locally:

```bash
docker compose up -d db
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # add ANTHROPIC_API_KEY, or set RAGKB_GENERATOR=extractive
ragkb ingest sample_docs
ragkb ask "What is the hotel limit in Paris?"
ragkb serve                     # API on :8000
cd web && npm install && npm run dev   # UI on :5173
```

For semantic embeddings, run [Ollama](https://ollama.com) locally and set
`RAGKB_EMBEDDER=ollama`, `RAGKB_OLLAMA_EMBEDDING_MODEL=nomic-embed-text`,
`RAGKB_EMBEDDING_DIM=768`, then `ragkb reset` and ingest again. The store records which
embedder built the index and refuses to mix vectors from two different models.

## Evaluation

The sample corpus is the handbook of a **fictional company**, so no model can answer from
memory: a correct answer proves retrieval and grounding worked. `evals/golden.jsonl` has 21
questions, two of them deliberately unanswerable.

```bash
python evals/run_eval.py                    # retrieval only: deterministic, runs in CI
python evals/run_eval.py --answers --judge  # generate answers and grade them with Claude
```

Retrieval results with the offline hashing embedder (top 5, 19 answerable questions):

| Mode | Hit rate | MRR |
| --- | --- | --- |
| keyword | 100.0% | 0.939 |
| vector (hashing embedder) | 78.9% | 0.620 |
| hybrid (RRF) | 94.7% | 0.774 |

Reading these honestly: the hashing embedder only captures word overlap, so on this small,
keyword-friendly corpus it adds noise and plain full-text search wins. Hybrid search is kept
as the default because it is the mode that holds up when questions are paraphrased, which is
where a semantic embedder earns its place; the table is the baseline to beat when switching
to one. CI fails if the hybrid hit rate drops below 90%.

Answers are checked in two layers: deterministic checks (expected facts present, the right
section cited, nothing cited for unanswerable questions) and an LLM judge that grades
correctness, faithfulness and abstention through a Pydantic schema.

## Design decisions

- **Citations from the API, not from the prompt.** Asking a model to write `[2]` invites
  invented references. Sending chunks as documents with citations enabled returns the quoted
  span and the document index, which the server maps back to stored chunks.
- **Rank fusion instead of score mixing.** Cosine similarity and `ts_rank` are on unrelated
  scales; RRF uses ranks only, so there is no weight to tune per corpus.
- **OR-based keyword queries.** `websearch_to_tsquery` ANDs every word and returns nothing
  for most natural-language questions. Terms are sanitised and OR-ed, and ranking does the rest.
- **Nothing retrieved means no model call.** The service answers "not found" itself rather
  than letting the model answer from memory.
- **A model-free generator.** The extractive generator makes the whole stack runnable and
  testable without credentials, and is a useful floor when judging generated answers.

## Tests

```bash
pytest                                                         # unit tests
RAGKB_TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag_test pytest   # + integration
cd web && npm test && npm run build
```

The integration tests wipe the database they are pointed at; use a dedicated one.
