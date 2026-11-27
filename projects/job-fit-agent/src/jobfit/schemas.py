"""Data contracts. The model fills these through structured outputs; code does the rest."""

from typing import Literal

from pydantic import BaseModel, Field

Importance = Literal["must_have", "nice_to_have"]
Status = Literal["met", "partial", "missing"]


class Requirement(BaseModel):
    skill: str = Field(description="Short name, e.g. 'Python' or 'RAG pipelines'.")
    detail: str = Field(description="What the posting asks for, in one sentence.")
    importance: Importance


class JobRequirements(BaseModel):
    title: str
    company: str = Field(description="Company name, or 'Unknown' if the posting hides it.")
    seniority: str = Field(description="As stated, e.g. 'Junior', '3+ years', 'Not stated'.")
    requirements: list[Requirement]
    responsibilities: list[str]


class Evidence(BaseModel):
    document: str = Field(description="File name of the profile document, e.g. 'cv.md'.")
    quote: str = Field(description="Exact text copied from that document, one sentence at most.")


class RequirementAssessment(BaseModel):
    skill: str
    importance: Importance
    status: Status
    evidence: list[Evidence]
    note: str = Field(description="One sentence explaining the status.")
    # Set by the verification step, never by the model.
    downgraded: bool = False


class Assessment(BaseModel):
    items: list[RequirementAssessment]


class FitScore(BaseModel):
    percent: int
    must_have_met: int
    must_have_total: int
    nice_to_have_met: int
    nice_to_have_total: int
    gaps: list[str]


class ReviewDecision(BaseModel):
    """What the person decides at the review checkpoint."""

    approved: bool
    emphasis: list[str] = Field(default_factory=list, description="Skills to lead with.")
    notes: str = ""
    language: str = "English"
