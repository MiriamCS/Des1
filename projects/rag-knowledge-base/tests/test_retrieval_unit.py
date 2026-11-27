import math

from ragkb.embeddings import HashingEmbedder
from ragkb.models import RetrievedChunk
from ragkb.retrieval import reciprocal_rank_fusion
from ragkb.store import keyword_query


def chunk(chunk_id: int, by: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, "doc", "T", "s.md", "H", f"c{chunk_id}", 0.0, (by,))


def test_rrf_rewards_chunks_found_by_both_retrievers():
    vector = [chunk(1, "vector"), chunk(2, "vector"), chunk(3, "vector")]
    keyword = [chunk(3, "keyword"), chunk(4, "keyword")]
    fused = reciprocal_rank_fusion([vector, keyword])
    assert fused[0].chunk_id == 3
    assert fused[0].matched_by == ("vector", "keyword")
    assert math.isclose(fused[0].score, 1 / 63 + 1 / 61)
    assert {c.chunk_id for c in fused} == {1, 2, 3, 4}


def test_rrf_limit_and_deterministic_ties():
    fused = reciprocal_rank_fusion([[chunk(2, "vector")], [chunk(1, "keyword")]], limit=1)
    assert [c.chunk_id for c in fused] == [1]  # equal scores fall back to the lower id
    assert reciprocal_rank_fusion([]) == []


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(64)
    a, b = embedder.embed(["the on-call rotation", "the on-call rotation"])
    assert a == b
    assert len(a) == 64
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-9)


def test_hashing_embedder_puts_similar_text_closer():
    embedder = HashingEmbedder(384)
    q, close, far = embedder.embed(
        ["hotel limit per night", "The hotel limit is 140 euros per night", "Rotate the keys"]
    )
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    assert dot(q, close) > dot(q, far)


def test_keyword_query_ors_terms_and_strips_tsquery_syntax():
    assert keyword_query("Who approves 3,000 euros?") == "who | approves | 000 | euros"
    assert keyword_query("a & b | !c:*") == ""
    assert keyword_query("hotel hotel Hotel") == "hotel"
