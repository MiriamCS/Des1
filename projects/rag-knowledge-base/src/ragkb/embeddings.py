"""Embedding providers behind one small interface."""

import hashlib
import math
import re
from typing import Protocol

import httpx

from .config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Deterministic bag-of-n-grams embedding using the hashing trick.

    No model download and no network, which makes tests and CI reproducible. It captures
    lexical overlap only, so use `OllamaEmbedder` (or any real model) for semantic recall.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        words = _TOKEN.findall(text.lower())
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for feature in self._features(text):
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[index] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class OllamaEmbedder:
    """Embeddings from a local Ollama server (`POST /api/embed`)."""

    def __init__(self, base_url: str, model: str, dim: int, timeout: float = 60.0) -> None:
        self.dim = dim
        self.name = f"ollama-{model}-{dim}"
        self._model = model
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post("/api/embed", json={"model": self._model, "input": texts})
        response.raise_for_status()
        vectors = response.json()["embeddings"]
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(
                f"{self._model} returned {len(vectors[0])}-dimensional vectors but "
                f"RAGKB_EMBEDDING_DIM is {self.dim}"
            )
        return vectors


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "ollama":
        return OllamaEmbedder(
            settings.ollama_url, settings.ollama_embedding_model, settings.embedding_dim
        )
    return HashingEmbedder(settings.embedding_dim)
