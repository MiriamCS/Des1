"""Deterministic steps: evidence verification, scoring, and the letter check.

Anything that can be decided by code is decided by code. The model proposes statuses and
quotes; these functions decide what is believed.
"""

import re

from .profile import Profile, normalize
from .schemas import FitScore, RequirementAssessment

NICE_TO_HAVE_WEIGHT = 0.4
_CREDIT = {"met": 1.0, "partial": 0.5, "missing": 0.0}


def verify(items: list[RequirementAssessment], profile: Profile) -> list[RequirementAssessment]:
    """Keep only quotes that really appear in the profile.

    A requirement marked met or partial that is left without a single verifiable quote is
    downgraded to missing. This is the guard against a model that is sure the candidate
    "must have" used something the documents never mention.
    """
    verified = []
    for item in items:
        evidence = [e for e in item.evidence if profile.contains(e.document, e.quote)]
        if item.status != "missing" and not evidence:
            item = item.model_copy(
                update={
                    "status": "missing",
                    "evidence": [],
                    "downgraded": True,
                    "note": f"No verifiable evidence in the profile. Model said: {item.note}",
                }
            )
        else:
            item = item.model_copy(update={"evidence": evidence})
        verified.append(item)
    return verified


def score(items: list[RequirementAssessment]) -> FitScore:
    must = [i for i in items if i.importance == "must_have"]
    nice = [i for i in items if i.importance == "nice_to_have"]
    earned = sum(_CREDIT[i.status] for i in must) + NICE_TO_HAVE_WEIGHT * sum(
        _CREDIT[i.status] for i in nice
    )
    possible = len(must) + NICE_TO_HAVE_WEIGHT * len(nice)
    return FitScore(
        percent=round(100 * earned / possible) if possible else 0,
        must_have_met=sum(i.status == "met" for i in must),
        must_have_total=len(must),
        nice_to_have_met=sum(i.status == "met" for i in nice),
        nice_to_have_total=len(nice),
        gaps=[i.skill for i in must if i.status == "missing"],
    )


def unsupported_claims(letter: str, items: list[RequirementAssessment]) -> list[str]:
    """Skills assessed as missing that the letter mentions anyway.

    A mention is not always a false claim ("I am now learning Kubernetes" is fine), so
    these are surfaced for the person to check rather than removed automatically.
    """
    text = normalize(letter)
    flagged = []
    for item in items:
        if item.status != "missing":
            continue
        pattern = r"(?<![\w])" + re.escape(normalize(item.skill)) + r"(?![\w])"
        if re.search(pattern, text):
            flagged.append(item.skill)
    return flagged
