# AI engineering projects

Three complete, tested projects that cover what AI Engineer roles ask for in practice:
retrieval-augmented generation, agents with tools, the Model Context Protocol, evaluation,
and the software engineering around them. Each one is a tool I can use myself, and each
runs without an API key in its tests.

| Project | What it is | Stack |
| --- | --- | --- |
| [`rag-knowledge-base`](projects/rag-knowledge-base) | Question answering over your own documents, where every claim links to the passage it came from | Python · FastAPI · Postgres + pgvector · Claude API · React + TypeScript · Docker · OpenTelemetry |
| [`job-fit-agent`](projects/job-fit-agent) | An agent that checks a job posting against your profile, verifies its own evidence and waits for your approval before drafting a letter | Python · LangGraph · Claude (structured outputs, tool calling) · SQLite checkpoints |
| [`notes-mcp-server`](projects/notes-mcp-server) | An MCP server that gives an assistant safe, searchable access to a folder of Markdown notes | TypeScript · MCP SDK · Zod · Vitest |

## What each project shows

| Skill asked for in AI Engineer postings | Where to look |
| --- | --- |
| RAG: chunking, embeddings, vector databases, hybrid search | `rag-knowledge-base`: `chunking.py`, `store.py`, `retrieval.py` |
| Grounded answers and citations | `rag-knowledge-base`: `generation.py` |
| Agents: tool calling, planning, workflows vs agents | `job-fit-agent`: `graph.py`, `tools.py` |
| Agent memory and human-in-the-loop | `job-fit-agent`: checkpointer and `interrupt()` in `graph.py` |
| Structured outputs | `job-fit-agent`: `schemas.py`; `rag-knowledge-base`: `evaluation.py` |
| Guardrails against hallucination | `job-fit-agent`: `scoring.py` (quote verification) |
| Evaluation: golden datasets, LLM-as-judge, regression gates | `rag-knowledge-base/evals`, `job-fit-agent/evals` |
| MCP: tools, resources, prompts | `notes-mcp-server`: `server.ts` |
| Backend APIs and streaming | `rag-knowledge-base`: `api.py` (FastAPI, SSE) |
| Frontend for AI features | `rag-knowledge-base/web` (React, TypeScript, streamed answers) |
| Observability | `rag-knowledge-base`: `telemetry.py` (OpenTelemetry) |
| Testing, Docker, CI/CD | Every project; [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

The list of skills comes from a review of current postings and published analyses of the
role; see [`docs/investigacion-ofertas.md`](docs/investigacion-ofertas.md) (in Spanish).

## Principles the three projects share

- **The model proposes, code verifies.** Citations are mapped back to stored passages,
  evidence quotes are checked against the source documents, scores are arithmetic.
- **Say "not found" instead of guessing.** Each project has an explicit path for missing
  information, and tests for it.
- **Evaluate, don't eyeball.** Retrieval quality gates CI; agent outputs are graded against
  labelled expectations.
- **Runnable without credentials.** Tests use real databases, real graphs and real protocol
  clients with scripted or model-free generators, so CI needs no secrets.

## Run the checks

```bash
# rag-knowledge-base
cd projects/rag-knowledge-base && docker compose up -d db
pip install -e ".[dev]" && pytest && python evals/run_eval.py

# job-fit-agent
cd projects/job-fit-agent && pip install -e ".[dev]" && pytest

# notes-mcp-server
cd projects/notes-mcp-server && npm install && npm test
```
