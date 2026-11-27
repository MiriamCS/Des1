"""The candidate's profile: a folder of Markdown documents, searchable by the agent.

A profile is more than a CV. Project write-ups, notes on past work and course lists all
count as evidence, and together they can be far larger than what is worth putting in a
prompt. So the agent gets tools to look things up instead of the whole folder.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_WORD = re.compile(r"[^\W_]+(?:[+#.-][^\W_]+)*[+#]*", re.UNICODE)  # keeps "C++", "Node.js", "CI-CD"


@dataclass(frozen=True)
class Section:
    document: str
    heading: str
    text: str

    @property
    def ref(self) -> str:
        return f"{self.document} > {self.heading}" if self.heading else self.document


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text)]


def normalize(text: str) -> str:
    """Whitespace- and case-insensitive form used to compare quotes with documents."""
    return " ".join(text.lower().split())


class Profile:
    def __init__(self, documents: dict[str, str]) -> None:
        if not documents:
            raise ValueError("the profile has no documents")
        self.documents = documents
        self.sections = [s for name, text in documents.items() for s in _split(name, text)]
        self._tokens = [tokenize(f"{s.heading} {s.text}") for s in self.sections]
        self._doc_freq: dict[str, int] = {}
        for tokens in self._tokens:
            for token in set(tokens):
                self._doc_freq[token] = self._doc_freq.get(token, 0) + 1
        self._avg_len = sum(len(t) for t in self._tokens) / max(len(self._tokens), 1)

    @classmethod
    def load(cls, folder: Path) -> "Profile":
        if not folder.is_dir():
            raise FileNotFoundError(f"profile folder not found: {folder}")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".md", ".txt"})
        return cls({p.name: p.read_text(encoding="utf-8") for p in files})

    def search(self, query: str, limit: int = 4) -> list[Section]:
        """BM25 ranking over sections. Small corpus, so no index beyond term counts."""
        terms = tokenize(query)
        k1, b, n = 1.5, 0.75, len(self.sections)
        scored = []
        for section, tokens in zip(self.sections, self._tokens, strict=True):
            score = 0.0
            for term in set(terms):
                tf = tokens.count(term)
                if tf == 0:
                    continue
                df = self._doc_freq[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(tokens) / self._avg_len))
            if score > 0:
                scored.append((score, section))
        scored.sort(key=lambda pair: -pair[0])
        return [section for _, section in scored[:limit]]

    def contains(self, document: str, quote: str) -> bool:
        """True when `quote` appears literally in `document` (ignoring case and spacing)."""
        text = self.documents.get(document)
        needle = normalize(quote).strip(" .\"'")
        return bool(text) and len(needle) >= 8 and needle in normalize(text)


def _split(document: str, text: str) -> list[Section]:
    sections: list[Section] = []
    heading, lines = "", []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append(Section(document, heading, body))

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            flush()
            heading, lines = match.group(2), []
        else:
            lines.append(line)
    flush()
    return sections
