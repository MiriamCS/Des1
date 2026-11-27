from .schemas import FitScore, JobRequirements, RequirementAssessment

_MARK = {"met": "✔", "partial": "~", "missing": "✘"}


def render_report(
    requirements: JobRequirements, items: list[RequirementAssessment], fit: FitScore
) -> str:
    lines = [
        f"# {requirements.title} — {requirements.company}",
        "",
        f"**Fit: {fit.percent}%**  ·  must-have {fit.must_have_met}/{fit.must_have_total} met"
        f"  ·  nice-to-have {fit.nice_to_have_met}/{fit.nice_to_have_total} met",
        "",
    ]
    for importance, title in (("must_have", "Must have"), ("nice_to_have", "Nice to have")):
        group = [i for i in items if i.importance == importance]
        if not group:
            continue
        lines += [f"## {title}", ""]
        for item in group:
            flag = " (downgraded: evidence could not be verified)" if item.downgraded else ""
            lines.append(f"- {_MARK[item.status]} **{item.skill}** — {item.note}{flag}")
            lines += [f'  - "{e.quote}" ({e.document})' for e in item.evidence]
        lines.append("")
    if fit.gaps:
        lines += ["## Gaps to close", "", *[f"- {gap}" for gap in fit.gaps], ""]
    return "\n".join(lines)
