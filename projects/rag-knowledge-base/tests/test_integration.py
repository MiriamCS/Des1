import json

import pytest
from fastapi.testclient import TestClient

from ragkb.api import create_app
from ragkb.config import Settings
from ragkb.embeddings import HashingEmbedder
from ragkb.generation import ExtractiveGenerator
from ragkb.store import EmbedderMismatchError, Store

pytestmark = pytest.mark.integration


def test_ingest_is_idempotent_and_replaces_changed_documents(service):
    first = service.ingest_text(title="Note", source="note.md", text="# Note\n\nThe sky is blue.")
    again = service.ingest_text(title="Note", source="note.md", text="# Note\n\nThe sky is blue.")
    assert first.changed and not again.changed
    assert first.document_id == again.document_id

    service.ingest_text(title="Note", source="note.md", text="# Note\n\nThe grass is green.")
    [doc] = service.documents()
    assert doc.chunks == 1
    assert service.search("green grass", top_k=1)[0].content == "The grass is green."
    assert all("blue" not in c.content for c in service.search("blue sky", top_k=5))


def test_empty_documents_are_rejected(service):
    with pytest.raises(ValueError):
        service.ingest_text(title="Empty", source="empty.md", text="\n\n")


def test_each_retriever_and_the_fusion(indexed):
    keyword = indexed.search("hotel price per night in Paris", top_k=3, mode="keyword")
    assert keyword[0].heading == "Expenses and Travel > Travel"
    assert keyword[0].matched_by == ("keyword",)

    vector = indexed.search("hotel price per night in Paris", top_k=3, mode="vector")
    assert vector and vector[0].matched_by == ("vector",)
    assert all(-1.0 <= c.score <= 1.0 for c in vector)

    hybrid = indexed.search("hotel price per night in Paris", top_k=3)
    assert hybrid[0].heading == "Expenses and Travel > Travel"
    assert set(hybrid[0].matched_by) == {"vector", "keyword"}


def test_keyword_search_survives_hostile_input(indexed):
    assert indexed.search("'; DROP TABLE chunks; -- & | ! :*", top_k=3, mode="keyword") == []
    assert indexed.search("???", top_k=3, mode="keyword") == []
    assert len(indexed.documents()) == 6


def test_switching_embedder_is_detected(indexed, settings):
    other = HashingEmbedder(384)
    other.name = "some-other-model-384"
    store = Store(settings.database_url, embedder_name=other.name, dim=384, fts_config="english")
    store.open()
    try:
        with pytest.raises(EmbedderMismatchError, match="ragkb reset"):
            store.init()
    finally:
        store.close()


@pytest.fixture
def client(indexed, settings: Settings):
    with TestClient(create_app(settings, ExtractiveGenerator(passages=1))) as test_client:
        yield test_client


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_ask_streams_sources_tokens_and_a_cited_final_answer(client):
    response = client.post("/ask", json={"question": "How long is the probation period?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources" and names[-1] == "final" and "token" in names

    sources = events[0][1]["sources"]
    final = events[-1][1]
    streamed = "".join(data["text"] for name, data in events if name == "token")
    assert streamed == "".join(s["text"] for s in final["segments"])
    assert "three months" in streamed
    assert final["grounded"] is True
    cited = final["segments"][0]["citations"][0]["source_index"]
    assert sources[cited]["heading"] == "Onboarding Guide > Probation"


def test_search_endpoint_and_validation(client):
    hits = client.post("/search", json={"question": "learning budget", "top_k": 2}).json()
    assert len(hits) == 2 and hits[0]["heading"] == "Onboarding Guide > Learning budget"
    assert client.post("/search", json={"question": "x", "mode": "bogus"}).status_code == 422
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x", "top_k": 500}).status_code == 422


def test_document_lifecycle_over_http(client):
    assert client.get("/health").json() == {"status": "ok", "documents": 6}
    created = client.post(
        "/documents/upload",
        files={"file": ("pets.md", b"# Pets\n\nDogs are welcome on Thursdays.", "text/markdown")},
    )
    assert created.status_code == 201
    assert created.json()["chunks"] == 1
    titles = [d["title"] for d in client.get("/documents").json()]
    assert "Pets" in titles

    assert client.delete(f"/documents/{created.json()['document_id']}").status_code == 204
    assert client.delete(f"/documents/{created.json()['document_id']}").status_code == 404
    assert client.delete("/documents/not-a-uuid").status_code == 404


def test_upload_rejects_unsupported_and_binary_files(client):
    pdf = client.post("/documents/upload", files={"file": ("a.pdf", b"%PDF", "application/pdf")})
    assert pdf.status_code == 415
    binary = client.post(
        "/documents/upload", files={"file": ("a.txt", b"\xff\xfe\x00", "text/plain")}
    )
    assert binary.status_code == 400
    empty = client.post("/documents/upload", files={"file": ("a.md", b"  \n", "text/markdown")})
    assert empty.status_code == 400
