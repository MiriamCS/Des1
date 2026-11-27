"""Evaluation: retrieval metrics (deterministic) and answer grading (checks + LLM judge)."""

import json
from dataclasses import dataclass
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field

from .generation import Answer
from .models import RetrievedChunk


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    source: str | None  # file name of the document holding the answer; None = unanswerable
    heading: str | None
    facts: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return self.source is not None


def load_cases(path: Path) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            cases.append(
                Case(raw["id"], raw["question"], raw["source"], raw["heading"], tuple(raw["facts"]))
            )
    return cases


def is_relevant(case: Case, chunk: RetrievedChunk) -> bool:
    """A chunk is relevant when it comes from the expected section of the expected file."""
    return (
        case.source is not None
        and Path(chunk.source).name == case.source
        and (case.heading is None or chunk.heading.endswith(case.heading))
    )


def first_relevant_rank(case: Case, chunks: list[RetrievedChunk]) -> int | None:
    return next((i for i, c in enumerate(chunks, start=1) if is_relevant(case, c)), None)


@dataclass(frozen=True)
class RetrievalMetrics:
    cases: int
    hit_rate: float  # share of questions whose relevant chunk is in the top k
    mrr: float  # mean reciprocal rank of the first relevant chunk


def retrieval_metrics(ranks: list[int | None]) -> RetrievalMetrics:
    if not ranks:
        return RetrievalMetrics(0, 0.0, 0.0)
    hits = [r for r in ranks if r is not None]
    return RetrievalMetrics(
        cases=len(ranks),
        hit_rate=len(hits) / len(ranks),
        mrr=sum(1.0 / r for r in hits) / len(ranks),
    )


# --- Answer grading -------------------------------------------------------------------

JUDGE_PROMPT = """\
You are grading one answer from a question-answering system that must answer only from \
the passages it was given.

<question>{question}</question>

<passages>
{passages}
</passages>

<answer>{answer}</answer>

<expected>{expected}</expected>

Grade three things independently:
- correct: the answer conveys the expected facts. When the expected value says the question \
is unanswerable, the answer is correct only if it says the documents do not contain the \
information.
- faithful: every factual statement in the answer is supported by the passages. An answer \
that only says the information is missing is faithful.
- abstained: the answer declines to answer because the information is not in the documents.

Judge the content, not the wording or length."""


class Verdict(BaseModel):
    reasoning: str = Field(description="One or two sentences justifying the grades.")
    correct: bool
    faithful: bool
    abstained: bool


class ClaudeJudge:
    def __init__(self, model: str = "claude-opus-5-5", client: anthropic.Anthropic | None = None):
        self._model = model
        self._client = client or anthropic.Anthropic()

    def grade(self, case: Case, chunks: list[RetrievedChunk], answer: Answer) -> Verdict:
        expected = (
            "Facts that must appear: " + "; ".join(case.facts)
            if case.answerable
            else "Unanswerable: the documents do not contain this information."
        )
        passages = "\n\n".join(f"[{i}] {c.content}" for i, c in enumerate(chunks, start=1))
        response = self._client.messages.parse(
            model=self._model,
            max_tokens=4000,
            output_config={"effort": "low"},
            output_format=Verdict,
            messages=[
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(
                        question=case.question,
                        passages=passages or "(none)",
                        answer=answer.text,
                        expected=expected,
                    ),
                }
            ],
        )
        if response.parsed_output is None:
            raise RuntimeError(f"The judge returned no verdict (stop: {response.stop_reason})")
        return response.parsed_output


@dataclass(frozen=True)
class AnswerChecks:
    """Deterministic checks that need no model and cannot drift."""

    facts_present: bool
    cited_expected_source: bool


def check_answer(case: Case, chunks: list[RetrievedChunk], answer: Answer) -> AnswerChecks:
    text = " ".join(answer.text.lower().split())
    cited = {c.source_index for s in answer.segments for c in s.citations}
    if not case.answerable:
        # For unanswerable questions the pass condition is: nothing was cited as support.
        return AnswerChecks(facts_present=True, cited_expected_source=not cited)
    return AnswerChecks(
        facts_present=all(fact.lower() in text for fact in case.facts),
        cited_expected_source=any(is_relevant(case, chunks[i]) for i in cited if i < len(chunks)),
    )
