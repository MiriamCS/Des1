import sqlite3

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from jobfit.graph import MAX_RESEARCH_TURNS, build_graph, collect_evidence
from jobfit.schemas import (
    Assessment,
    Evidence,
    JobRequirements,
    Requirement,
    RequirementAssessment,
)

from .conftest import ScriptedModel

REQUIREMENTS = JobRequirements(
    title="AI Engineer",
    company="Meridian Health",
    seniority="3+ years",
    requirements=[
        Requirement(skill="Python", detail="3+ years of Python", importance="must_have"),
        Requirement(skill="Kubernetes", detail="Run workloads on k8s", importance="must_have"),
        Requirement(skill="LangGraph", detail="Agent framework", importance="nice_to_have"),
        Requirement(skill="Terraform", detail="IaC", importance="nice_to_have"),
    ],
    responsibilities=["Ship RAG features", "Build agents"],
)

PYTHON_QUOTE = "Built a document question-answering service in Python with FastAPI"
LANGGRAPH_QUOTE = "Built with LangGraph"

ASSESSMENT = Assessment(
    items=[
        RequirementAssessment(
            skill="python",  # different casing than the requirement: must still align
            importance="nice_to_have",  # wrong on purpose: extraction's importance wins
            status="met",
            evidence=[Evidence(document="cv.md", quote=PYTHON_QUOTE)],
            note="Three years of Python services.",
        ),
        RequirementAssessment(
            skill="Kubernetes",
            importance="must_have",
            status="met",  # hallucinated: the profile never mentions it
            evidence=[Evidence(document="cv.md", quote="Operated Kubernetes clusters on AWS")],
            note="Deploys to AWS, so Kubernetes is likely.",
        ),
        RequirementAssessment(
            skill="LangGraph",
            importance="nice_to_have",
            status="met",
            evidence=[Evidence(document="projects.md", quote=LANGGRAPH_QUOTE)],
            note="Side project.",
        ),
        # Terraform is left out on purpose.
    ]
)


def call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def research_script():
    return [
        REQUIREMENTS,
        AIMessage("", tool_calls=[call("list_documents", {}, "c1")]),
        AIMessage(
            "",
            tool_calls=[
                call("search_profile", {"query": "Python FastAPI"}, "c2"),
                call("search_profile", {"query": "Kubernetes"}, "c3"),
                call("search_profile", {"query": "LangGraph"}, "c4"),
            ],
        ),
        AIMessage("All requirements researched."),
        ASSESSMENT,
    ]


CONFIG = {"configurable": {"thread_id": "t1"}}


def run_to_review(profile, posting, extra=()):
    model = ScriptedModel([*research_script(), *extra])
    graph = build_graph(model, profile, checkpointer=InMemorySaver())
    graph.invoke({"posting": posting}, CONFIG)
    return model, graph


def test_run_pauses_at_review_with_a_verified_assessment(profile, posting):
    model, graph = run_to_review(profile, posting)
    snapshot = graph.get_state(CONFIG)
    assert snapshot.next == ("review",)
    assert model.remaining == 0

    state = snapshot.values
    by_skill = {i.skill: i for i in state["assessment"]}
    assert list(by_skill) == ["Python", "Kubernetes", "LangGraph", "Terraform"]
    assert by_skill["Python"].status == "met" and by_skill["Python"].importance == "must_have"
    assert by_skill["Kubernetes"].status == "missing" and by_skill["Kubernetes"].downgraded
    assert by_skill["LangGraph"].status == "met"
    assert by_skill["Terraform"].note == "Not assessed by the model."

    # (1 + 0) + 0.4 * (1 + 0) = 1.4 of 2.8
    assert state["score"].percent == 50
    assert state["score"].gaps == ["Kubernetes"]

    [pending] = snapshot.tasks[0].interrupts
    assert pending.value["score"]["percent"] == 50
    assert pending.value["question"].startswith("Draft a cover letter")


def test_tools_really_ran_and_their_passages_reach_the_assessor(profile, posting):
    model, graph = run_to_review(profile, posting)
    messages = graph.get_state(CONFIG).values["messages"]
    results = [m for m in messages if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["c1", "c2", "c3", "c4"]
    assert results[2].content == "No section matches 'Kubernetes'."

    assess_prompt = model.prompts[-1]
    assert "[cv.md > Software Engineer, Northwind Logistics (2024 – present)]" in assess_prompt
    assert LANGGRAPH_QUOTE in assess_prompt
    assert "No section matches" not in assess_prompt  # only labelled passages are evidence
    assert "- [must_have] Kubernetes: Run workloads on k8s" in assess_prompt


def test_approval_drafts_a_letter_from_verified_evidence_only(profile, posting):
    letter = AIMessage("I build Python services and I am keen to learn Kubernetes.")
    model, graph = run_to_review(profile, posting, extra=[letter])
    decision = {"approved": True, "emphasis": ["Python"], "notes": "Keep it short"}
    state = graph.invoke(Command(resume=decision), CONFIG)

    assert state["letter"] == letter.content
    assert state["letter_warnings"] == ["Kubernetes"]
    assert graph.get_state(CONFIG).next == ()

    [prompt] = model.prompts[-1]
    assert f'- Python (met): "{PYTHON_QUOTE}"' in prompt.content
    assert "Operated Kubernetes clusters" not in prompt.content  # the fake quote is gone
    assert "<gaps>\nKubernetes, Terraform\n</gaps>" in prompt.content
    assert "Emphasise: Python" in prompt.content and "in English" in prompt.content


def test_rejection_ends_the_run_without_calling_the_model_again(profile, posting):
    model, graph = run_to_review(profile, posting)
    state = graph.invoke(Command(resume={"approved": False}), CONFIG)
    assert "letter" not in state
    assert model.remaining == 0
    assert graph.get_state(CONFIG).next == ()


def test_a_paused_run_survives_a_process_restart(profile, posting, tmp_path):
    db = tmp_path / "checkpoints.sqlite"
    with sqlite3.connect(db, check_same_thread=False) as connection:
        first = build_graph(
            ScriptedModel(research_script()), profile, checkpointer=SqliteSaver(connection)
        )
        first.invoke({"posting": posting}, CONFIG)

    # A new connection, a new graph and a new model: only the database carries the state.
    with sqlite3.connect(db, check_same_thread=False) as connection:
        second = build_graph(
            ScriptedModel([AIMessage("Dear team, ...")]),
            profile,
            checkpointer=SqliteSaver(connection),
        )
        assert second.get_state(CONFIG).next == ("review",)
        state = second.invoke(Command(resume={"approved": True, "language": "Spanish"}), CONFIG)
    assert state["letter"] == "Dear team, ..."
    assert state["decision"].language == "Spanish"
    assert state["score"].percent == 50


def test_research_is_capped_when_the_model_never_stops_searching(profile, posting):
    endless = [
        AIMessage("", tool_calls=[call("search_profile", {"query": f"q{i}"}, f"c{i}")])
        for i in range(MAX_RESEARCH_TURNS)
    ]
    model = ScriptedModel([REQUIREMENTS, *endless, ASSESSMENT])
    graph = build_graph(model, profile, checkpointer=InMemorySaver())
    graph.invoke({"posting": posting}, CONFIG)
    state = graph.get_state(CONFIG)
    assert state.next == ("review",)
    assert state.values["research_turns"] == MAX_RESEARCH_TURNS
    assert model.remaining == 0


def test_collect_evidence_deduplicates_and_keeps_only_labelled_passages():
    messages = [
        ToolMessage("cv.md: Summary, Experience", tool_call_id="1"),
        ToolMessage("[cv.md > A]\nalpha\n\n[cv.md > B]\nbeta", tool_call_id="2"),
        ToolMessage("[cv.md > B]\nbeta", tool_call_id="3"),
        ToolMessage("No section matches 'x'.", tool_call_id="4"),
    ]
    assert collect_evidence(messages) == "[cv.md > A]\nalpha\n\n[cv.md > B]\nbeta"
