"""Tools the research step can call. They are closures over one loaded profile."""

from langchain_core.tools import BaseTool, tool

from .profile import Profile

MAX_SECTION_CHARS = 1500


def build_tools(profile: Profile) -> list[BaseTool]:
    def render(sections) -> str:
        return "\n\n".join(f"[{s.ref}]\n{s.text[:MAX_SECTION_CHARS]}" for s in sections)

    @tool
    def list_documents() -> str:
        """List the documents in the candidate's profile with their section headings.

        Call this first to see what evidence exists before searching.
        """
        lines = []
        for name in profile.documents:
            headings = [s.heading for s in profile.sections if s.document == name and s.heading]
            lines.append(f"{name}: {', '.join(headings) or '(no headings)'}")
        return "\n".join(lines)

    @tool
    def search_profile(query: str) -> str:
        """Search the candidate's profile by keywords and return the best matching sections.

        Use short keyword queries naming a technology or activity ("Docker CI/CD",
        "vector database", "taught workshops"), one topic per call. Matching is lexical,
        so try synonyms when a search returns nothing ("Kubernetes" then "k8s").
        """
        sections = profile.search(query)
        return render(sections) if sections else f"No section matches '{query}'."

    @tool
    def read_document(name: str) -> str:
        """Read one profile document in full. `name` is a file name from list_documents."""
        if name not in profile.documents:
            return f"No document named '{name}'. Available: {', '.join(profile.documents)}"
        return f"[{name}]\n{profile.documents[name]}"

    return [list_documents, search_profile, read_document]
