"""Run the evaluation suite against the sample corpus.

    python evals/run_eval.py                 # retrieval only: deterministic, no API key
    python evals/run_eval.py --answers       # also generate and grade answers
    python evals/run_eval.py --answers --judge   # add the LLM judge (needs ANTHROPIC_API_KEY)

Exits non-zero when hybrid retrieval drops below --min-hit-rate, so it can gate CI.
"""

import argparse
import json
import sys
from pathlib import Path

from ragkb.config import get_settings
from ragkb.evaluation import (
    ClaudeJudge,
    check_answer,
    first_relevant_rank,
    load_cases,
    retrieval_metrics,
)
from ragkb.generation import Final
from ragkb.service import RagService

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden", type=Path, default=ROOT / "evals" / "golden.jsonl")
    parser.add_argument("--docs", type=Path, default=ROOT / "sample_docs")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--min-hit-rate", type=float, default=0.9)
    parser.add_argument("--answers", action="store_true", help="generate and check answers")
    parser.add_argument("--judge", action="store_true", help="grade answers with an LLM judge")
    parser.add_argument("--report", type=Path, help="write per-case results as JSON")
    args = parser.parse_args()

    settings = get_settings()
    service = RagService.from_settings(settings)
    service.store.open()
    try:
        service.store.init()
        indexed = service.ingest_path(args.docs)
        print(f"Corpus: {len(indexed)} documents, {sum(r.chunks for r in indexed)} chunks")
        cases = load_cases(args.golden)
        answerable = [c for c in cases if c.answerable]

        print(f"\nRetrieval over {len(answerable)} answerable questions (top {args.top_k})")
        print(f"{'mode':<10}{'hit rate':>10}{'MRR':>8}")
        report: dict = {"retrieval": {}, "answers": []}
        hybrid_hit_rate = 0.0
        for mode in ("keyword", "vector", "hybrid"):
            ranks = [
                first_relevant_rank(c, service.search(c.question, top_k=args.top_k, mode=mode))
                for c in answerable
            ]
            metrics = retrieval_metrics(ranks)
            report["retrieval"][mode] = {"hit_rate": metrics.hit_rate, "mrr": metrics.mrr}
            print(f"{mode:<10}{metrics.hit_rate:>10.2%}{metrics.mrr:>8.3f}")
            if mode == "hybrid":
                hybrid_hit_rate = metrics.hit_rate
                for case, rank in zip(answerable, ranks, strict=True):
                    if rank is None:
                        print(f"  miss: {case.id}")

        if args.answers:
            judge = ClaudeJudge(settings.claude_model) if args.judge else None
            print(f"\nAnswers ({settings.generator} generator)")
            totals = {"facts": 0, "cited": 0, "correct": 0, "faithful": 0}
            for case in cases:
                chunks, events = service.ask(case.question, top_k=args.top_k)
                answer = next(e.answer for e in events if isinstance(e, Final))
                checks = check_answer(case, chunks, answer)
                row = {
                    "id": case.id,
                    "facts_present": checks.facts_present,
                    "cited_expected_source": checks.cited_expected_source,
                }
                totals["facts"] += checks.facts_present
                totals["cited"] += checks.cited_expected_source
                if judge:
                    verdict = judge.grade(case, chunks, answer)
                    row |= verdict.model_dump()
                    totals["correct"] += verdict.correct
                    totals["faithful"] += verdict.faithful
                report["answers"].append(row)
                flags = " ".join(
                    f"{k}={'ok' if v else 'FAIL'}"
                    for k, v in row.items()
                    if k != "id" and isinstance(v, bool)
                )
                print(f"  {case.id:<24}{flags}")
            n = len(cases)
            print(f"\n  expected facts present: {totals['facts']}/{n}")
            print(f"  citation check passed:  {totals['cited']}/{n}")
            if judge:
                print(f"  judged correct:         {totals['correct']}/{n}")
                print(f"  judged faithful:        {totals['faithful']}/{n}")

        if args.report:
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

        if hybrid_hit_rate < args.min_hit_rate:
            print(f"\nFAIL: hybrid hit rate {hybrid_hit_rate:.2%} < {args.min_hit_rate:.2%}")
            return 1
        return 0
    finally:
        service.store.close()


if __name__ == "__main__":
    sys.exit(main())
