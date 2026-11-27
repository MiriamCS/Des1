# jobfit — a LangGraph agent that checks a job posting against your profile

Give it a job posting and a folder with your CV and project notes. It extracts what the
posting asks for, **searches your documents for evidence**, tells you what you meet, what you
partly meet and what is missing, and, once you approve, drafts a cover letter that only says
things your documents can back up.

```
$ jobfit analyze examples/postings/ai-engineer.md --profile examples/profile

# AI Engineer — Meridian Health
**Fit: 50%**  ·  must-have 1/2 met  ·  nice-to-have 1/2 met

## Must have
- ✔ **Python** — Three years of Python services.
  - "Built a document question-answering service in Python with FastAPI" (cv.md)
- ✘ **Kubernetes** — No verifiable evidence in the profile. (downgraded: evidence could not be verified)
...
Paused for review. Continue with:
  jobfit resume 3f9a1c2e --profile examples/profile --approve --emphasis Python
```

(Output shape from the test fixtures; the real run lists every requirement of the posting.)

## What it demonstrates

| Area | How it is done here |
| --- | --- |
| Agent orchestration | **LangGraph** state machine: one agentic node inside a deterministic workflow |
| Tool calling | The research node explores the profile with three tools (list, search, read), in parallel calls, with a turn cap |
| Structured outputs | Requirements and assessments are Pydantic schemas filled through native JSON-schema outputs |
| Guardrails | Every evidence quote is checked against the source documents; unverifiable claims are downgraded by code, not by prompt |
| Human in the loop | `interrupt()` pauses before any letter is written; the person approves, rejects or steers |
| Memory / persistence | SQLite checkpointer: a paused run resumes days later, in another process |
| Evaluation | Labelled expectations for the example posting; reports status accuracy and fabrication rate |
| Testing | 17 tests drive the whole graph with a scripted chat model: no network, no API key |

## The graph

```mermaid
graph TD;
    START([start]) --> extract;
    extract --> research;
    research -.->|tool calls| tools;
    tools --> research;
    research -.->|done or turn cap| assess;
    assess --> verify;
    verify --> review;
    review -.->|approved| draft;
    review -.->|rejected| END([end]);
    draft --> check;
    check --> END;
```

| Node | Kind | What it does |
| --- | --- | --- |
| `extract` | LLM, structured | Posting → list of requirements, each must-have or nice-to-have |
| `research` ⇄ `tools` | **agent loop** | The model decides what to look up in the profile and when it has seen enough |
| `assess` | LLM, structured | Status per requirement, with quotes copied from the retrieved passages |
| `verify` | code | Drops quotes that are not in the documents, downgrades unsupported claims, computes the score |
| `review` | human | Pauses the run with the report; resumes on the person's decision |
| `draft` | LLM | Cover letter from verified evidence only, in the requested language |
| `check` | code | Flags any skill assessed as missing that the letter mentions anyway |

## Design decisions

- **Workflow where the steps are known, agent where they are not.** Only evidence gathering
  is open-ended (which terms to search, when to try a synonym, when to stop), so only that
  node is a tool-calling loop. The rest is a fixed pipeline that is cheaper to run and easy
  to test.
- **The model proposes, code decides.** The fit percentage is arithmetic over statuses, the
  importance of a requirement always comes from the extraction step, and a requirement the
  model skips is counted as missing. The model cannot improve the score by being optimistic.
- **Quotes are verified, not trusted.** A claim such as "deploys to AWS, so Kubernetes is
  likely" is exactly the failure this tool must not have, since the output goes into a real
  application. A status survives only if at least one quote exists verbatim in the profile.
- **Tools over a big prompt.** A profile folder grows (project write-ups, notes, course
  lists). The agent retrieves what each requirement needs with BM25 search instead of
  receiving everything every time.
- **The person stays in charge of what gets sent.** Nothing is drafted before approval, and
  the final check reports doubtful mentions instead of silently editing the letter.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-ant-...

jobfit analyze examples/postings/ai-engineer.md --profile examples/profile
jobfit resume <thread-id> --profile examples/profile --approve \
    --emphasis "RAG" "evaluation" --language Spanish --notes "Mention I can start in January"
```

`examples/profile` is a fictional candidate. Point `--profile` at a folder with your own CV
and notes in Markdown or plain text. Runs are stored in `.jobfit/checkpoints.sqlite`.

Configuration (environment or `.env`): `JOBFIT_MODEL` (default `claude-opus-5-5`),
`JOBFIT_EFFORT` (`low` to `max`, default `medium`).

## Tests and evaluation

```bash
pytest                      # offline: scripted model, real graph, real tools, real checkpointer
python evals/run_eval.py    # real model; needs ANTHROPIC_API_KEY
```

The tests script the model's replies, including a hallucinated Kubernetes claim and a
skipped requirement, and assert that the graph downgrades the first, fills in the second,
pauses for review, survives a restart on SQLite and stops a model that never stops searching.

The eval runs the real model on the example posting and compares each status with
`evals/expected.json`. It also counts downgrades: how often the model claimed evidence that
does not exist, which is the number to watch when changing the model, the effort level or
the prompts.

## Layout

```
src/jobfit/
  graph.py     nodes, edges, state
  tools.py     the three profile tools
  profile.py   document loading, section splitting, BM25 search, quote matching
  scoring.py   verification, scoring, letter check (all deterministic)
  prompts.py   one prompt per LLM node
  schemas.py   Pydantic contracts
  llm.py       model and settings
  cli.py       analyze / resume
```
