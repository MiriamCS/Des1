"""Hybrid retrieval: vector + keyword candidates fused with Reciprocal Rank Fusion."""

from dataclasses import replace

from .embeddings import Embedder
from .models import RetrievedChunk
from .store import Store
from .telemetry import tracer


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]], *, k: int = 60, limit: int | None = None
) -> list[RetrievedChunk]:
    """Merge ranked lists by summing 1 / (k + rank) per chunk.

    RRF only uses ranks, so cosine similarities and ts_rank scores, which live on
    different scales, never have to be normalised against each other.
    """
    scores: dict[int, float] = {}
    best: dict[int, RetrievedChunk] = {}
    matched: dict[int, tuple[str, ...]] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            best.setdefault(chunk.chunk_id, chunk)
            matched[chunk.chunk_id] = tuple(
                dict.fromkeys(matched.get(chunk.chunk_id, ()) + chunk.matched_by)
            )
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    fused = [replace(best[cid], score=scores[cid], matched_by=matched[cid]) for cid in ordered]
    return fused[:limit] if limit is not None else fused


class Retriever:
    def __init__(self, store: Store, embedder: Embedder, *, candidates: int = 24):
        self._store = store
        self._embedder = embedder
        self._candidates = candidates

    def retrieve(self, question: str, *, top_k: int, mode: str = "hybrid") -> list[RetrievedChunk]:
        if mode not in {"hybrid", "vector", "keyword"}:
            raise ValueError(f"unknown retrieval mode: {mode}")
        with tracer.start_as_current_span("ragkb.retrieve") as span:
            span.set_attribute("ragkb.retrieval.mode", mode)
            span.set_attribute("ragkb.retrieval.top_k", top_k)
            rankings: list[list[RetrievedChunk]] = []
            if mode in {"hybrid", "vector"}:
                [embedding] = self._embedder.embed([question])
                rankings.append(self._store.vector_search(embedding, self._candidates))
            if mode in {"hybrid", "keyword"}:
                rankings.append(self._store.keyword_search(question, self._candidates))
            results = reciprocal_rank_fusion(rankings, limit=top_k)
            span.set_attribute("ragkb.retrieval.results", len(results))
            return results
