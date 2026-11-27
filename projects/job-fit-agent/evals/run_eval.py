"""Run the agent on the example posting with the real model and grade its assessment.

    python evals/run_eval.py          # needs ANTHROPIC_API_KEY

Two numbers come out:
- status accuracy: share of labelled skills whose status is one of the accepted ones.
  Labels are matched by keyword because the model chooses how to name each requirement.
- downgrades: requirements the model called met/partial with quotes that do not exist in
  the profile. This is the fabrication rate the verification step protects against.
"""

import json
import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from jobfit.graph import build_graph
from jobfit.llm import Settings, build_model
from jobfit.profile import Profile
from jobfit.schemas import RequirementAssessment

ROOT = Path(__file__).resolve().parent.parent


def grade(items: list[RequirementAssessment], expected: dict[str, list[str]]) -> list[dict]:
    rows = []
    for keyword, accepted in expected.items():
        matches = [i for i in items if keyword.lower() in i.skill.lower()]
        rows.append(
            {
                "keyword": keyword,
                "accepted": accepted,
                "found": [f"{i.skill}={i.status}" for i in matches],
                # A skill the extraction step missed entirely counts as a failure.
                "ok": bool(matches) and all(i.status in accepted for i in matches),
            }
        )
    return rows


def main() -> int:
    spec = json.loads((ROOT / "evals" / "expected.json").read_text())
    profile = Profile.load(ROOT / spec["profile"])
    graph = build_graph(build_model(Settings()), profile, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "eval"}}
    graph.invoke({"posting": (ROOT / spec["posting"]).read_text()}, config)
    state = graph.get_state(config).values

    rows = grade(state["assessment"], spec["expected"])
    for row in rows:
        mark = "ok  " if row["ok"] else "FAIL"
        print(
            f"{mark} {row['keyword']:<14} want {'/'.join(row['accepted']):<12} "
            f"got {', '.join(row['found']) or '(not extracted)'}"
        )
    passed = sum(r["ok"] for r in rows)
    downgraded = [i.skill for i in state["assessment"] if i.downgraded]
    print(f"\nstatus accuracy: {passed}/{len(rows)}")
    print(f"downgrades (unverifiable evidence): {len(downgraded)} {downgraded or ''}")
    print(f"research turns: {state['research_turns']}   fit: {state['score'].percent}%")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
