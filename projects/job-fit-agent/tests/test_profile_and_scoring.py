import pytest

from jobfit.profile import Profile, tokenize
from jobfit.schemas import Evidence, RequirementAssessment
from jobfit.scoring import score, unsupported_claims, verify
from jobfit.tools import build_tools


def item(skill, status, importance="must_have", evidence=()):
    return RequirementAssessment(
        skill=skill,
        importance=importance,
        status=status,
        evidence=[Evidence(document=d, quote=q) for d, q in evidence],
        note="n",
    )


def test_tokenizer_keeps_technology_names_whole():
    assert tokenize("C++, Node.js and CI/CD (k8s)") == ["c++", "node.js", "and", "ci", "cd", "k8s"]


def test_profile_is_split_into_sections_and_searchable(profile):
    refs = [s.ref for s in profile.sections]
    assert "cv.md > Software Engineer, Northwind Logistics (2024 – present)" in refs
    top = profile.search("LangGraph agent")[0]
    assert top.ref == "projects.md > Recipe assistant"
    assert profile.search("kubernetes terraform") == []


def test_search_ranks_rare_terms_above_common_ones(profile):
    assert profile.search("pgvector Python")[0].document == "cv.md"
    assert "pgvector" in profile.search("pgvector Python")[0].text


def test_quote_checking_ignores_case_and_spacing_but_not_content(profile):
    assert profile.contains("cv.md", "deployed services to AWS   with docker")
    assert profile.contains("cv.md", '"Deployed services to AWS with Docker and GitHub Actions."')
    assert not profile.contains("cv.md", "Deployed services to Kubernetes with Docker")
    assert not profile.contains("projects.md", "Deployed services to AWS with Docker")
    assert not profile.contains("nope.md", "Deployed services to AWS with Docker")
    assert not profile.contains("cv.md", "Python")  # too short to count as evidence


def test_empty_profiles_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        Profile.load(tmp_path)
    with pytest.raises(FileNotFoundError):
        Profile.load(tmp_path / "missing")


def test_verify_drops_fake_quotes_and_downgrades_unsupported_claims(profile):
    real = ("cv.md", "Deployed services to AWS with Docker and GitHub Actions")
    fake = ("cv.md", "Ran production workloads on Kubernetes for two years")
    verified = verify(
        [
            item("Docker", "met", evidence=[real, fake]),
            item("Kubernetes", "met", evidence=[fake]),
            item("Terraform", "missing"),
        ],
        profile,
    )
    docker, kubernetes, terraform = verified
    assert docker.status == "met" and [e.quote for e in docker.evidence] == [real[1]]
    assert kubernetes.status == "missing" and kubernetes.downgraded
    assert kubernetes.evidence == [] and "No verifiable evidence" in kubernetes.note
    assert terraform.status == "missing" and not terraform.downgraded


def test_score_weights_must_haves_above_nice_to_haves():
    fit = score(
        [
            item("Python", "met"),
            item("RAG", "partial"),
            item("Kubernetes", "missing"),
            item("LangGraph", "met", "nice_to_have"),
            item("Terraform", "missing", "nice_to_have"),
        ]
    )
    # (1 + 0.5 + 0) + 0.4 * (1 + 0) = 1.9 of 3 + 0.4 * 2 = 3.8
    assert fit.percent == 50
    assert (fit.must_have_met, fit.must_have_total) == (1, 3)
    assert (fit.nice_to_have_met, fit.nice_to_have_total) == (1, 2)
    assert fit.gaps == ["Kubernetes"]
    assert score([]).percent == 0


def test_letter_check_flags_missing_skills_as_whole_words():
    items = [item("Kubernetes", "missing"), item("Go", "missing"), item("Python", "met")]
    letter = "I have shipped Python services. I am going to learn Kubernetes next."
    assert unsupported_claims(letter, items) == ["Kubernetes"]  # "going" is not "Go"


def test_tools_expose_the_profile(profile):
    tools = {t.name: t for t in build_tools(profile)}
    assert set(tools) == {"list_documents", "search_profile", "read_document"}
    assert "cv.md: Summary" in tools["list_documents"].invoke({})
    found = tools["search_profile"].invoke({"query": "MCP server TypeScript"})
    assert found.startswith("[projects.md > MCP server for my reading notes]")
    assert tools["search_profile"].invoke({"query": "kubernetes"}).startswith("No section")
    assert tools["read_document"].invoke({"name": "x.md"}).startswith("No document named")
    assert tools["read_document"].invoke({"name": "cv.md"}).startswith("[cv.md]\n# Alex Moreno")
