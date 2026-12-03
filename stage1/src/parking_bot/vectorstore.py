"""Vector store access for static knowledge (Milvus in production).

``KnowledgeBase`` is the only thing the rest of the app talks to. It enforces the
data-level guardrail as an allow-list (fail-closed): only chunks tagged
``sensitivity == "public"`` are returned, by the backend filter *and* by a second,
in-process check (defence in depth). A chunk with a missing or misspelled tag is
never returned. Private documents are not even embedded by ``ingest`` (they would
otherwise be sent to the embedding provider).

Backends implement the small ``VectorBackend`` protocol so tests can swap the
Milvus Lite backend for an in-memory one without touching business logic.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from parking_bot.config import Settings

logger = logging.getLogger(__name__)

PRIVATE = "private"
PUBLIC = "public"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:\-]+$")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A retrieved chunk plus its relevance score (backend-specific scale)."""

    chunk_id: str
    doc_id: str
    title: str
    category: str
    content: str
    score: float
    metadata: dict = field(default_factory=dict)

    def to_state(self) -> dict:
        """Serialisable form stored in the LangGraph state (no private payloads)."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "score": round(self.score, 4),
        }


def _check_safe(value: str) -> str:
    if not _SAFE_ID.match(value):
        raise ValueError(f"Unsafe identifier for filter expression: {value!r}")
    return value


class VectorBackend(Protocol):
    def upsert(self, documents: Sequence[Document], ids: Sequence[str]) -> None: ...

    def delete_doc_except(self, doc_id: str, keep_ids: Sequence[str]) -> int: ...

    def doc_ids(self) -> set[str]: ...

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Similarity search restricted to ``sensitivity == "public"`` chunks."""
        ...

    def count(self) -> int: ...


class MilvusBackend:
    """``langchain_milvus.Milvus`` wrapper (Milvus Lite file or Milvus server)."""

    def __init__(
        self,
        embeddings: Embeddings,
        *,
        uri: str,
        collection_name: str,
        token: str | None = None,
        drop_old: bool = False,
    ) -> None:
        from langchain_milvus import Milvus

        connection_args: dict = {"uri": uri}
        if token:
            connection_args["token"] = token
        self._store = Milvus(
            embedding_function=embeddings,
            collection_name=collection_name,
            connection_args=connection_args,
            index_params={"index_type": "AUTOINDEX", "metric_type": "COSINE"},
            consistency_level="Strong",
            auto_id=False,
            drop_old=drop_old,
        )

    @property
    def _has_collection(self) -> bool:
        return self._store.col is not None

    def upsert(self, documents: Sequence[Document], ids: Sequence[str]) -> None:
        if not documents:
            return
        if self._has_collection:
            self._store.upsert(ids=list(ids), documents=list(documents))
        else:  # first write creates the collection schema from the metadata keys
            self._store.add_documents(list(documents), ids=list(ids))

    def delete_doc_except(self, doc_id: str, keep_ids: Sequence[str]) -> int:
        if not self._has_collection:
            return 0
        expr = f'doc_id == "{_check_safe(doc_id)}"'
        if keep_ids:
            quoted = ", ".join(f'"{_check_safe(i)}"' for i in keep_ids)
            expr += f" and pk not in [{quoted}]"
        stale = self._store.get_pks(expr) or []
        if stale:
            self._store.delete(ids=[str(pk) for pk in stale])
        return len(stale)

    def doc_ids(self) -> set[str]:
        if not self._has_collection:
            return set()
        rows = self._store.client.query(
            self._store.collection_name, filter='pk != ""', output_fields=["doc_id"]
        )
        return {str(row["doc_id"]) for row in rows}

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        if not self._has_collection:
            return []
        expr = f'sensitivity == "{PUBLIC}"'  # allow-list: unknown/missing tags never match
        return self._store.similarity_search_with_score(query, k=k, expr=expr)

    def count(self) -> int:
        if not self._has_collection:
            return 0
        rows = self._store.client.query(
            self._store.collection_name, filter='pk != ""', output_fields=["count(*)"]
        )
        return int(rows[0]["count(*)"]) if rows else 0


class InMemoryBackend:
    """In-process backend (tests, quick experiments). Same semantics as Milvus."""

    def __init__(self, embeddings: Embeddings) -> None:
        self._store = InMemoryVectorStore(embedding=embeddings)

    def upsert(self, documents: Sequence[Document], ids: Sequence[str]) -> None:
        if documents:
            self._store.add_documents(list(documents), ids=list(ids))

    def delete_doc_except(self, doc_id: str, keep_ids: Sequence[str]) -> int:
        keep = set(keep_ids)
        stale = [
            key
            for key, record in self._store.store.items()
            if record["metadata"].get("doc_id") == doc_id and key not in keep
        ]
        if stale:
            self._store.delete(stale)
        return len(stale)

    def doc_ids(self) -> set[str]:
        return {str(r["metadata"].get("doc_id")) for r in self._store.store.values()}

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        def _filter(doc: Document) -> bool:
            return doc.metadata.get("sensitivity") == PUBLIC

        return self._store.similarity_search_with_score(query, k=k, filter=_filter)

    def count(self) -> int:
        return len(self._store.store)


class KnowledgeBase:
    """Retrieval facade used by ingestion, graph nodes and evaluation."""

    def __init__(self, backend: VectorBackend, *, default_k: int = 4) -> None:
        self.backend = backend
        self.default_k = default_k

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        k = k or self.default_k
        results = self.backend.search(query, k)
        chunks: list[RetrievedChunk] = []
        for doc, score in results:
            meta = dict(doc.metadata)
            if meta.get("sensitivity") != PUBLIC:
                # Should never happen thanks to the backend filter; log loudly if it does.
                logger.warning("Backend returned a non-public chunk; dropping %s", meta.get("pk"))
                continue
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("pk") or doc.id or ""),
                    doc_id=str(meta.get("doc_id", "")),
                    title=str(meta.get("title", "")),
                    category=str(meta.get("category", "")),
                    content=doc.page_content,
                    score=float(score),
                    metadata=meta,
                )
            )
        return chunks

    def count(self) -> int:
        return self.backend.count()


def create_knowledge_base(
    settings: Settings, embeddings: Embeddings, *, drop_old: bool = False
) -> KnowledgeBase:
    """Production factory: Milvus Lite (file URI) or Milvus server (http URI)."""
    settings.ensure_local_dirs()
    token = settings.milvus_token.get_secret_value() if settings.milvus_token else None
    backend = MilvusBackend(
        embeddings,
        uri=settings.milvus_uri,
        collection_name=settings.milvus_collection,
        token=token,
        drop_old=drop_old,
    )
    return KnowledgeBase(backend, default_k=settings.retriever_k)
