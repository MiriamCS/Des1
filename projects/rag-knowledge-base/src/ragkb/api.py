"""HTTP API. `/ask` streams Server-Sent Events: sources, then tokens, then the final answer."""

import json
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .generation import Final, GenerationError, Generator, Token
from .models import RetrievedChunk
from .service import SUPPORTED_SUFFIXES, RagService
from .telemetry import configure_tracing

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SearchRequest(AskRequest):
    mode: str = Field(default="hybrid", pattern="^(hybrid|vector|keyword)$")


class TextDocument(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    source: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1)


def _source(index: int, chunk: RetrievedChunk) -> dict:
    return {
        "index": index,
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "title": chunk.title,
        "heading": chunk.heading,
        "source": chunk.source,
        "content": chunk.content,
        "score": round(chunk.score, 5),
        "matched_by": list(chunk.matched_by),
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None, generator: Generator | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_tracing()
        service = RagService.from_settings(settings, generator)
        service.store.open()
        service.store.init()
        app.state.service = service
        yield
        service.store.close()

    app = FastAPI(title="ragkb", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def service(request: Request) -> RagService:
        return request.app.state.service

    @app.get("/health")
    def health(svc: RagService = Depends(service)) -> dict:
        return {"status": "ok", "documents": len(svc.documents())}

    @app.get("/documents")
    def list_documents(svc: RagService = Depends(service)) -> list[dict]:
        return [asdict(d) for d in svc.documents()]

    @app.post("/documents", status_code=201)
    def add_document(doc: TextDocument, svc: RagService = Depends(service)) -> dict:
        return asdict(svc.ingest_text(title=doc.title, source=doc.source, text=doc.text))

    @app.post("/documents/upload", status_code=201)
    async def upload_document(file: UploadFile, svc: RagService = Depends(service)) -> dict:
        name = file.filename or "upload.md"
        suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(415, f"Only {', '.join(sorted(SUPPORTED_SUFFIXES))} files")
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 5 MB")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(400, "File is not valid UTF-8 text") from exc
        title = next(
            (ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")),
            name.rsplit(".", 1)[0],
        )
        try:
            result = svc.ingest_text(title=title, source=f"upload:{name}", text=text)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return asdict(result)

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(document_id: str, svc: RagService = Depends(service)) -> None:
        try:
            deleted = svc.store.delete_document(document_id)
        except Exception as exc:  # malformed uuid
            raise HTTPException(404, "Document not found") from exc
        if not deleted:
            raise HTTPException(404, "Document not found")

    @app.post("/search")
    def search(body: SearchRequest, svc: RagService = Depends(service)) -> list[dict]:
        chunks = svc.search(body.question, top_k=body.top_k, mode=body.mode)
        return [_source(i, c) for i, c in enumerate(chunks)]

    @app.post("/ask")
    def ask(body: AskRequest, svc: RagService = Depends(service)) -> StreamingResponse:
        chunks, events = svc.ask(body.question, top_k=body.top_k)

        def stream() -> Iterator[str]:
            yield _sse("sources", {"sources": [_source(i, c) for i, c in enumerate(chunks)]})
            try:
                for event in events:
                    if isinstance(event, Token):
                        yield _sse("token", {"text": event.text})
                    elif isinstance(event, Final):
                        answer = event.answer
                        yield _sse(
                            "final",
                            {
                                "segments": [
                                    {
                                        "text": s.text,
                                        "citations": [asdict(c) for c in s.citations],
                                    }
                                    for s in answer.segments
                                ],
                                "grounded": answer.grounded,
                                "stop_reason": answer.stop_reason,
                                "model": answer.model,
                                "usage": {
                                    "input_tokens": answer.input_tokens,
                                    "output_tokens": answer.output_tokens,
                                },
                            },
                        )
            except GenerationError as exc:
                yield _sse("error", {"message": str(exc)})

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
