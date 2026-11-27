from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    """A passage ready to be embedded and stored."""

    ordinal: int
    heading: str
    content: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: str
    title: str
    source: str
    heading: str
    content: str
    score: float
    # Which retrievers surfaced this chunk ("vector", "keyword"), kept for debugging and evals.
    matched_by: tuple[str, ...] = field(default_factory=tuple)
