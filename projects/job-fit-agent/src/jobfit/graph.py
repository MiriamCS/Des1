"""The agent as a LangGraph state machine.

    extract ─▶ research ⇄ tools ─▶ assess ─▶ verify ─▶ review ─▶ draft ─▶ check
                (agent loop)        (LLM)     (code)   (human)    (LLM)    (code)

Only `research` is agentic: the model decides what to look up and when it has seen enough.
Everything around it is a fixed workflow, because those steps are known in advance and are
easier to test, trace and trust that way.
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from . import prompts
from .profile import Profile
from .schemas import (
    Assessment,
    FitScore,
    JobRequirements,
    RequirementAssessment,
    ReviewDecision,
)
from .scoring import score, unsupported_claims, verify
from .tools import build_tools

MAX_RESEARCH_TURNS = 12


class State(TypedDict, total=False):
    posting: str
    requirements: JobRequirements
    messages: Annotated[list[AnyMessage], add_messages]  # research scratchpad
    research_turns: int
    assessment: list[RequirementAssessment]
    score: FitScore
    decision: ReviewDecision
    letter: str
    letter_warnings: list[str]


def _requirement_lines(requirements: JobRequirements) -> str:
    return "\n".join(f"- [{r.importance}] {r.skill}: {r.detail}" for r in requirements.requirements)


def collect_evidence(messages: list[AnyMessage]) -> str:
    """Everything the tools returned, de-duplicated, in the order it was found."""
    seen: dict[str, None] = {}
    for message in messages:
        if isinstance(message, ToolMessage) and isinstance(message.content, str):
            for passage in message.content.split("\n\n["):
                passage = passage if passage.startswith("[") else "[" + passage
                if "]\n" in passage:  # labelled passages only; skips listings and misses
                    seen.setdefault(passage.strip())
    return "\n\n".join(seen)


def build_graph(
    model: BaseChatModel,
    profile: Profile,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    tools = build_tools(profile)
    researcher = model.bind_tools(tools)
    # json_schema = native structured outputs. The default method forces a tool call,
    # which current Claude models reject.
    extractor = model.with_structured_output(JobRequirements, method="json_schema")
    assessor = model.with_structured_output(Assessment, method="json_schema")

    def extract(state: State) -> State:
        requirements = extractor.invoke(prompts.EXTRACT.format(posting=state["posting"]))
        brief = prompts.RESEARCH.format(
            title=requirements.title,
            company=requirements.company,
            requirements=_requirement_lines(requirements),
        )
        return {"requirements": requirements, "messages": [HumanMessage(brief)]}

    def research(state: State) -> State:
        response = researcher.invoke(state["messages"])
        return {"messages": [response], "research_turns": state.get("research_turns", 0) + 1}

    def after_research(state: State) -> Literal["tools", "assess"]:
        wants_tools = bool(getattr(state["messages"][-1], "tool_calls", None))
        # The turn cap bounds cost if the model keeps searching; what it found so far is used.
        if wants_tools and state.get("research_turns", 0) < MAX_RESEARCH_TURNS:
            return "tools"
        return "assess"

    def assess(state: State) -> State:
        requirements = state["requirements"]
        result = assessor.invoke(
            prompts.ASSESS.format(
                requirements=_requirement_lines(requirements),
                evidence=collect_evidence(state["messages"]) or "(no passages were found)",
            )
        )
        return {"assessment": _align(result.items, requirements)}

    def verify_and_score(state: State) -> State:
        verified = verify(state["assessment"], profile)
        return {"assessment": verified, "score": score(verified)}

    def review(state: State) -> State:
        # Pauses the run and hands the report to a person. The graph resumes, possibly days
        # later and in another process, when it is invoked with Command(resume=...).
        answer = interrupt(
            {
                "score": state["score"].model_dump(),
                "assessment": [item.model_dump() for item in state["assessment"]],
                "question": "Draft a cover letter from this assessment?",
            }
        )
        return {"decision": ReviewDecision.model_validate(answer)}

    def after_review(state: State) -> Literal["draft", "__end__"]:
        return "draft" if state["decision"].approved else END

    def draft(state: State) -> State:
        requirements, decision = state["requirements"], state["decision"]
        supported = [i for i in state["assessment"] if i.status != "missing"]
        evidence = "\n".join(
            f"- {i.skill} ({i.status}): " + " | ".join(f'"{e.quote}"' for e in i.evidence)
            for i in supported
        )
        gaps = [i.skill for i in state["assessment"] if i.status == "missing"]
        response = model.invoke(
            prompts.DRAFT.format(
                language=decision.language,
                title=requirements.title,
                company=requirements.company,
                responsibilities="; ".join(requirements.responsibilities) or "not listed",
                emphasis=", ".join(decision.emphasis) or "the strongest must-have matches",
                notes=decision.notes or "none",
                evidence=evidence or "(none)",
                gaps=", ".join(gaps) or "none",
            )
        )
        return {"letter": response.text.strip()}

    def check_letter(state: State) -> State:
        return {"letter_warnings": unsupported_claims(state["letter"], state["assessment"])}

    graph = StateGraph(State)
    graph.add_node("extract", extract)
    graph.add_node("research", research)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("assess", assess)
    graph.add_node("verify", verify_and_score)
    graph.add_node("review", review)
    graph.add_node("draft", draft)
    graph.add_node("check", check_letter)

    graph.add_edge(START, "extract")
    graph.add_edge("extract", "research")
    graph.add_conditional_edges("research", after_research)
    graph.add_edge("tools", "research")
    graph.add_edge("assess", "verify")
    graph.add_edge("verify", "review")
    graph.add_conditional_edges("review", after_review)
    graph.add_edge("draft", "check")
    graph.add_edge("check", END)
    return graph.compile(checkpointer=checkpointer)


def _align(
    items: list[RequirementAssessment], requirements: JobRequirements
) -> list[RequirementAssessment]:
    """Make the assessment cover exactly the extracted requirements.

    Importance always comes from the extraction step, and a requirement the model skipped
    is recorded as missing, so the score cannot be improved by leaving items out.
    """
    by_skill = {item.skill.strip().lower(): item for item in items}
    aligned = []
    for requirement in requirements.requirements:
        item = by_skill.get(requirement.skill.strip().lower())
        if item is None:
            item = RequirementAssessment(
                skill=requirement.skill,
                importance=requirement.importance,
                status="missing",
                evidence=[],
                note="Not assessed by the model.",
            )
        aligned.append(
            item.model_copy(
                update={"skill": requirement.skill, "importance": requirement.importance}
            )
        )
    return aligned
