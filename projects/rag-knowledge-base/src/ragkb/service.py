"""Application service: the operations the API, the CLI and the evals share."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_markdown
from .config import Settings
from .embeddings import Embedder, build_embedder
from .generation import Event, Generator, build_generator
from .models import RetrievedChunk
from .retrieval import Retriever
from .store import DocumentInfo, Store
from .telemetry import tracer

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    source: str
    chunks: int
    changed: bool


class RagService:
    def __init__(
        self, settings: Settings, store: Store, embedder: Embedder, generator: Generator
    ) -> None:
        self.settings = settings
        self.store = store
        self._embedder = embedder
        self._generator = generator
        self._retriever = Retriever(store, embedder, candidates=settings.candidates)

    @classmethod
    def from_settings(cls, settings: Settings, generator: Generator | None = None) -> "RagService":
        embedder = build_embedder(settings)
        store = Store(
            settings.database_url,
            embedder_name=embedder.name,
            dim=embedder.dim,
            fts_config=settings.fts_config,
        )
        return cls(settings, store, embedder, generator or build_generator(settings))

    def ingest_text(self, *, title: str, source: str, text: str) -> IngestResult:
        with tracer.start_as_current_span("ragkb.ingest") as span:
            chunks = chunk_markdown(
                text,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            if not chunks:
                raise ValueError(f"{source} has no text to index")
            # The heading is embedded with the passage: "Expenses > Travel" is often the
            # only place the topic of a short paragraph is named.
            embeddings = self._embedder.embed([f"{c.heading}\n{c.content}" for c in chunks])
            document_id, changed = self.store.upsert_document(
                title=title, source=source, text=text, chunks=chunks, embeddings=embeddings
            )
            span.set_attribute("ragkb.ingest.chunks", len(chunks))
            span.set_attribute("ragkb.ingest.changed", changed)
            return IngestResult(document_id, source, len(chunks), changed)

    def ingest_path(self, path: Path) -> list[IngestResult]:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        results = []
        for file in files:
            if file.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            text = file.read_text(encoding="utf-8")
            results.append(self.ingest_text(title=_title(text, file), source=str(file), text=text))
        return results

    def documents(self) -> list[DocumentInfo]:
        return self.store.list_documents()

    def search(
        self, question: str, *, top_k: int | None = None, mode: str = "hybrid"
    ) -> list[RetrievedChunk]:
        return self._retriever.retrieve(question, top_k=top_k or self.settings.top_k, mode=mode)

    def ask(
        self, question: str, *, top_k: int | None = None
    ) -> tuple[list[RetrievedChunk], Iterator[Event]]:
        chunks = self.search(question, top_k=top_k)
        return chunks, self._generator.stream(question, chunks)


def _title(text: str, file: Path) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return file.stem.replace("-", " ").replace("_", " ").title()
