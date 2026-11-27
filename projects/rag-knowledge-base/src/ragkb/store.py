"""Postgres + pgvector storage: documents, chunks, and the two candidate retrievers.

Vectors travel as pgvector text literals ('[0.1, 0.2]') cast with ::vector, so no
driver-side type registration is needed.
"""

import hashlib
import re
from dataclasses import dataclass

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .models import Chunk, RetrievedChunk

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


class EmbedderMismatchError(RuntimeError):
    """The database was indexed with a different embedder than the one configured."""


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    title: str
    source: str
    chunks: int


def _schema(dim: int) -> str:
    return f"""
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS rag_meta (key text PRIMARY KEY, value text NOT NULL);
    CREATE TABLE IF NOT EXISTS documents (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        title text NOT NULL,
        source text NOT NULL UNIQUE,
        content_hash text NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE IF NOT EXISTS chunks (
        id bigserial PRIMARY KEY,
        document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        ordinal int NOT NULL,
        heading text NOT NULL,
        content text NOT NULL,
        embedding vector({dim}) NOT NULL,
        tsv tsvector NOT NULL
    );
    CREATE INDEX IF NOT EXISTS chunks_embedding_idx
        ON chunks USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
    CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);
    """


def keyword_query(question: str) -> str:
    """Turn a natural-language question into an OR tsquery.

    `websearch_to_tsquery` ANDs every term, which returns nothing for most full-sentence
    questions. OR-ing the terms and letting `ts_rank_cd` order the results keeps recall;
    stop words are dropped later by the text-search configuration itself.
    """
    terms = dict.fromkeys(t.lower() for t in _WORD.findall(question) if len(t) > 1)
    return " | ".join(terms)


class Store:
    def __init__(self, database_url: str, *, embedder_name: str, dim: int, fts_config: str):
        self._dim = dim
        self._embedder_name = embedder_name
        self._fts = fts_config
        self._pool = ConnectionPool(
            database_url,
            min_size=1,
            max_size=5,
            kwargs={"row_factory": dict_row},
            open=False,
        )

    def open(self) -> None:
        self._pool.open(wait=True)

    def close(self) -> None:
        self._pool.close()

    def init(self) -> None:
        """Create the schema and check it matches the configured embedder."""
        with self._pool.connection() as conn:
            conn.execute(_schema(self._dim))
            row = conn.execute("SELECT value FROM rag_meta WHERE key = 'embedder'").fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO rag_meta (key, value) VALUES ('embedder', %s)",
                    (self._embedder_name,),
                )
            elif row["value"] != self._embedder_name:
                raise EmbedderMismatchError(
                    f"The index was built with '{row['value']}' but '{self._embedder_name}' is "
                    "configured. Vectors from different embedders are not comparable: run "
                    "`ragkb reset` and ingest again."
                )

    def reset(self) -> None:
        with self._pool.connection() as conn:
            conn.execute("DROP TABLE IF EXISTS chunks, documents, rag_meta CASCADE")

    def upsert_document(
        self,
        *,
        title: str,
        source: str,
        text: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> tuple[str, bool]:
        """Store a document. Returns (document id, whether anything changed)."""
        if len(chunks) != len(embeddings):
            raise ValueError("one embedding per chunk is required")
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        with self._pool.connection() as conn, conn.transaction():
            existing = conn.execute(
                "SELECT id, content_hash FROM documents WHERE source = %s FOR UPDATE", (source,)
            ).fetchone()
            if existing and existing["content_hash"] == content_hash:
                return str(existing["id"]), False
            if existing:
                conn.execute("DELETE FROM documents WHERE id = %s", (existing["id"],))
            doc_id = conn.execute(
                "INSERT INTO documents (title, source, content_hash) VALUES (%s, %s, %s) "
                "RETURNING id",
                (title, source, content_hash),
            ).fetchone()["id"]
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (document_id, ordinal, heading, content, embedding, tsv) "
                    "VALUES (%s, %s, %s, %s, %s::vector, "
                    "to_tsvector(%s::regconfig, %s || ' ' || %s))",
                    [
                        (
                            doc_id,
                            c.ordinal,
                            c.heading,
                            c.content,
                            str(e),
                            self._fts,
                            c.heading,
                            c.content,
                        )
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )
            return str(doc_id), True

    def delete_document(self, document_id: str) -> bool:
        with self._pool.connection() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            return cur.rowcount > 0

    def list_documents(self) -> list[DocumentInfo]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT d.id, d.title, d.source, count(c.id) AS chunks FROM documents d "
                "LEFT JOIN chunks c ON c.document_id = d.id "
                "GROUP BY d.id ORDER BY d.title"
            ).fetchall()
        return [DocumentInfo(str(r["id"]), r["title"], r["source"], r["chunks"]) for r in rows]

    _SELECT = (
        "SELECT c.id AS chunk_id, c.document_id, d.title, d.source, c.heading, c.content, "
        "{score} AS score FROM chunks c JOIN documents d ON d.id = c.document_id "
    )

    def vector_search(self, embedding: list[float], limit: int) -> list[RetrievedChunk]:
        sql = (
            self._SELECT.format(score="1 - (c.embedding <=> %(q)s::vector)")
            + "ORDER BY c.embedding <=> %(q)s::vector LIMIT %(limit)s"
        )
        with self._pool.connection() as conn:
            rows = conn.execute(sql, {"q": str(embedding), "limit": limit}).fetchall()
        return [self._row(r, "vector") for r in rows]

    def keyword_search(self, question: str, limit: int) -> list[RetrievedChunk]:
        query = keyword_query(question)
        if not query:
            return []
        sql = (
            self._SELECT.format(score="ts_rank_cd(c.tsv, q.query)")
            + ", to_tsquery(%(cfg)s::regconfig, %(query)s) AS q(query) "
            "WHERE c.tsv @@ q.query ORDER BY score DESC, c.id LIMIT %(limit)s"
        )
        with self._pool.connection() as conn:
            rows = conn.execute(sql, {"cfg": self._fts, "query": query, "limit": limit}).fetchall()
        return [self._row(r, "keyword") for r in rows]

    @staticmethod
    def _row(row: dict, retriever: str) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=row["chunk_id"],
            document_id=str(row["document_id"]),
            title=row["title"],
            source=row["source"],
            heading=row["heading"],
            content=row["content"],
            score=float(row["score"]),
            matched_by=(retriever,),
        )
