from pathlib import Path

from ragkb.evaluation import (
    Case,
    check_answer,
    first_relevant_rank,
    load_cases,
    retrieval_metrics,
)
from ragkb.generation import Answer, Citation, Segment
from ragkb.models import RetrievedChunk

GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "golden.jsonl"
CASE = Case("meals", "Meal allowance?", "expenses.md", "Meals", ("45 euros",))
UNANSWERABLE = Case("leave", "Parental leave?", None, None, ())


def chunk(source: str, heading: str) -> RetrievedChunk:
    return RetrievedChunk(1, "d", "T", source, heading, "text", 0.1)


def answer(text: str, cited: tuple[int, ...] = ()) -> Answer:
    return Answer((Segment(text, tuple(Citation(i, "q") for i in cited)),), "end_turn", "m")


def test_golden_file_is_well_formed():
    cases = load_cases(GOLDEN)
    assert len(cases) == len({c.id for c in cases}) >= 20
    assert all(c.facts for c in cases if c.answerable)
    assert sum(not c.answerable for c in cases) >= 2
    docs = GOLDEN.parent.parent / "sample_docs"
    for case in cases:
        if case.answerable:
            text = " ".join((docs / case.source).read_text().split())
            assert f"## {case.heading}" in text, case.id
            assert all(fact in text for fact in case.facts), case.id


def test_relevance_needs_the_right_file_and_section():
    chunks = [
        chunk("/data/expenses.md", "Expenses and Travel > Travel"),
        chunk("/data/remote-work.md", "Remote Work Policy > Meals"),
        chunk("/data/expenses.md", "Expenses and Travel > Meals"),
    ]
    assert first_relevant_rank(CASE, chunks) == 3
    assert first_relevant_rank(CASE, chunks[:2]) is None
    assert first_relevant_rank(UNANSWERABLE, chunks) is None


def test_retrieval_metrics():
    metrics = retrieval_metrics([1, 2, None, 4])
    assert metrics.cases == 4
    assert metrics.hit_rate == 0.75
    assert metrics.mrr == (1 + 0.5 + 0.25) / 4
    assert retrieval_metrics([]).hit_rate == 0.0


def test_answer_checks_for_answerable_questions():
    chunks = [chunk("expenses.md", "Expenses and Travel > Meals"), chunk("on-call.md", "X")]
    good = check_answer(CASE, chunks, answer("Up to 45 EUROS per day.", cited=(0,)))
    assert good.facts_present and good.cited_expected_source
    wrong_source = check_answer(CASE, chunks, answer("45 euros", cited=(1,)))
    assert wrong_source.facts_present and not wrong_source.cited_expected_source
    assert not check_answer(CASE, chunks, answer("50 euros", cited=(0,))).facts_present


def test_unanswerable_questions_pass_only_when_nothing_is_cited():
    chunks = [chunk("expenses.md", "Meals")]
    assert check_answer(UNANSWERABLE, chunks, answer("Not in the documents.")).cited_expected_source
    assert not check_answer(UNANSWERABLE, chunks, answer("12 weeks", (0,))).cited_expected_source
