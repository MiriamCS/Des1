import importlib.util
from pathlib import Path

from jobfit.schemas import RequirementAssessment

_spec = importlib.util.spec_from_file_location(
    "run_eval", Path(__file__).resolve().parent.parent / "evals" / "run_eval.py"
)
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)


def item(skill, status):
    return RequirementAssessment(
        skill=skill, importance="must_have", status=status, evidence=[], note=""
    )


def test_grading_matches_by_keyword_and_fails_on_unextracted_skills():
    rows = run_eval.grade(
        [item("Docker and CI/CD", "met"), item("Kubernetes workloads", "partial")],
        {"Docker": ["met"], "Kubernetes": ["missing"], "Terraform": ["missing"]},
    )
    assert [r["ok"] for r in rows] == [True, False, False]
    assert rows[2]["found"] == []
