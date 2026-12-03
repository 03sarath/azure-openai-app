"""Shared pytest fixtures for testing RAG services with real FAISS and LangChain."""

from __future__ import annotations

import hashlib
from pathlib import Path

import faiss  # noqa: F401 — preload FAISS OpenMP runtime before pytest plugins
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class DeterministicEmbeddings(Embeddings):
    """Deterministic local embeddings for fast, offline FAISS testing."""

    dimension: int = 16

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [float(b) / 255.0 for b in digest[: self.dimension]]
        norm = sum(x * x for x in raw) ** 0.5 or 1.0
        return [x / norm for x in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def fake_embeddings() -> DeterministicEmbeddings:
    """Return deterministic embeddings compatible with FAISS."""
    return DeterministicEmbeddings()


@pytest.fixture
def fake_llm() -> RunnableLambda:
    """Return a deterministic runnable chat model returning an AIMessage."""

    def _respond(prompt_value: object) -> AIMessage:
        text = str(prompt_value)
        return AIMessage(content=f"Mock answer based on prompt ({len(text)} chars)")

    return RunnableLambda(_respond)


@pytest.fixture
def sample_data_dir(tmp_path: Path) -> Path:
    """Create temporary sample travel documents."""
    data_dir = tmp_path / "data" / "qna"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "Andaman.txt").write_text(
        "AMAZING ANDAMAN\nDuration: 5 Nights / 6 Days\nVisits Port Blair and Havelock.",
        encoding="utf-8",
    )
    (data_dir / "Paris.txt").write_text(
        "ROMANTIC PARIS\nDuration: 4 Nights / 5 Days\nPackage fee: EUR 1200 per person.",
        encoding="utf-8",
    )
    return data_dir
