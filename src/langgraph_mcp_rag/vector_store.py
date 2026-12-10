"""Markdown chunking and RBAC-prefiltered local TF-cosine vector store."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_ROLE_DIRECTIVE_RE = re.compile(r"<!--\s*roles:\s*([a-zA-Z0-9_,\s-]+)\s*-->")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9À-ÿ_]+")


class DocumentChunk(BaseModel):
    """A single indexed Markdown section with RBAC metadata."""

    chunk_id: str
    content: str
    source: str
    section: str
    allowed_roles: list[str] = Field(default_factory=lambda: ["sales_rep", "manager"])
    metadata: dict[str, Any] = Field(default_factory=dict)


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    dot = sum(vec_a[t] * vec_b[t] for t in common)
    if dot == 0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def chunk_markdown(
    text: str,
    *,
    source: str = "politicas.md",
    default_roles: list[str] | None = None,
) -> list[DocumentChunk]:
    """Split Markdown into section-level chunks and extract `<!-- roles: ... -->` metadata."""
    base_roles = list(default_roles) if default_roles is not None else ["sales_rep", "manager"]
    lines = text.splitlines()

    sections: list[tuple[str, list[str], list[str]]] = []
    current_title = "Geral"
    current_roles = list(base_roles)
    current_lines: list[str] = []

    for line in lines:
        role_match = _ROLE_DIRECTIVE_RE.search(line)
        if role_match:
            parsed_roles = [r.strip() for r in role_match.group(1).split(",") if r.strip()]
            if parsed_roles:
                current_roles = parsed_roles
            continue

        if line.startswith("## "):
            if current_lines and any(ln.strip() for ln in current_lines):
                sections.append((current_title, current_roles, current_lines))
            current_title = line.removeprefix("## ").strip()
            current_roles = list(base_roles)
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and any(ln.strip() for ln in current_lines):
        sections.append((current_title, current_roles, current_lines))

    chunks: list[DocumentChunk] = []
    for idx, (title, roles, body_lines) in enumerate(sections, start=1):
        content = "\n".join(body_lines).strip()
        if not content:
            continue
        chunks.append(
            DocumentChunk(
                chunk_id=f"{Path(source).stem}-{idx}",
                content=content,
                source=source,
                section=title,
                allowed_roles=roles,
                metadata={"section": title, "source": source},
            )
        )
    return chunks


class RBACVectorStore:
    """In-memory deterministic TF-cosine vector store with mandatory RBAC pre-filtering."""

    def __init__(self, chunks: list[DocumentChunk] | None = None) -> None:
        self._chunks: list[DocumentChunk] = []
        self._vectors: dict[str, Counter[str]] = {}
        if chunks:
            self.add_chunks(chunks)

    @classmethod
    def from_markdown_file(cls, path: str | Path) -> RBACVectorStore:
        """Load and index a Markdown policy file."""
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_markdown(text, source=file_path.name)
        return cls(chunks=chunks)

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Index document chunks into the local store."""
        for chunk in chunks:
            self._chunks.append(chunk)
            self._vectors[chunk.chunk_id] = Counter(_tokenize(chunk.content))

    def search(
        self,
        query: str,
        *,
        user_role: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Pre-filter chunks by `allowed_roles` BEFORE computing vector similarity."""
        if not user_role:
            return []

        # Security boundary: metadata RBAC pre-filtering happens before scoring/ranking.
        authorized_chunks = [c for c in self._chunks if user_role in c.allowed_roles]
        if not authorized_chunks:
            return []

        query_vec = Counter(_tokenize(query))
        scored: list[tuple[float, DocumentChunk]] = []
        for chunk in authorized_chunks:
            score = _cosine_similarity(query_vec, self._vectors[chunk.chunk_id])
            if score >= min_score:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, chunk in scored[:top_k]:
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "section": chunk.section,
                    "source": chunk.source,
                    "allowed_roles": list(chunk.allowed_roles),
                    "score": round(score, 4),
                    "content": chunk.content,
                }
            )
        return results


class QdrantRBACAdapter:
    """Optional Qdrant adapter demonstrating native metadata pre-filtering."""

    def __init__(self, client: Any, collection_name: str = "commercial_policies") -> None:
        self.client = client
        self.collection_name = collection_name

    def build_role_filter(self, user_role: str) -> Any:
        """Build a Qdrant Filter enforcing `allowed_roles` before ANN search."""
        from qdrant_client import models

        return models.Filter(
            must=[
                models.FieldCondition(
                    key="allowed_roles",
                    match=models.MatchAny(any=[user_role]),
                )
            ]
        )
