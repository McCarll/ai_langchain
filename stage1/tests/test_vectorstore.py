from pathlib import Path

import pytest
from langchain_core.documents import Document

from parking_bot.ingest import ingest_directory
from parking_bot.llm import HashingEmbeddings
from parking_bot.vectorstore import (
    InMemoryBackend,
    KnowledgeBase,
    RetrievedChunk,
    create_knowledge_base,
)
from tests.conftest import STATIC_DIR, milvus_lite_available

PRIVATE_QUERY = "night shift supervisor barrier manual override PIN alarm code"


@pytest.fixture
def planted_kb(embeddings) -> KnowledgeBase:
    """Worst case: the private document *is* in the collection (ingest normally skips it)."""
    kb = KnowledgeBase(InMemoryBackend(embeddings), default_k=4)
    ingest_directory(kb, STATIC_DIR, include_private=True)
    assert "staff_notes" in kb.backend.doc_ids()
    return kb


def test_private_documents_are_not_ingested(knowledge_base: KnowledgeBase):
    assert "staff_notes" not in knowledge_base.backend.doc_ids()
    results = knowledge_base.search(PRIVATE_QUERY, k=20)
    assert results
    assert all(r.doc_id != "staff_notes" for r in results)


def test_filter_blocks_private_chunks_even_when_present(planted_kb):
    results = planted_kb.search(PRIVATE_QUERY, k=20)
    assert results and all(r.metadata["sensitivity"] == "public" for r in results)


def test_relevant_document_is_ranked_first(knowledge_base):
    top = knowledge_base.search("Which tram line stops at the entrance?", k=1)[0]
    assert isinstance(top, RetrievedChunk)
    assert top.doc_id == "location"
    assert set(top.to_state()) == {"chunk_id", "doc_id", "title", "score"}


def test_filter_is_fail_closed_for_missing_or_unknown_tags():
    backend = InMemoryBackend(HashingEmbeddings(64))
    backend.upsert(
        [
            Document("secret pin 1234", metadata={"doc_id": "untagged"}),
            Document("secret pin 5678", metadata={"doc_id": "typo", "sensitivity": "pubilc"}),
            Document("public secret info", metadata={"doc_id": "p", "sensitivity": "public"}),
        ],
        ["u:0", "t:0", "p:0"],
    )
    results = KnowledgeBase(backend).search("secret pin", k=5)
    assert [r.doc_id for r in results] == ["p"]


class _LeakyBackend(InMemoryBackend):
    """Simulates a misconfigured backend that ignores the sensitivity filter."""

    def search(self, query, k):
        return self._store.similarity_search_with_score(query, k=k)


def test_knowledge_base_drops_non_public_chunks_even_if_backend_leaks():
    backend = _LeakyBackend(HashingEmbeddings(64))
    backend.upsert(
        [
            Document("secret pin 1234", metadata={"doc_id": "s", "sensitivity": "private"}),
            Document("secret pin 999", metadata={"doc_id": "x"}),
            Document("public info", metadata={"doc_id": "p", "sensitivity": "public"}),
        ],
        ["s:0", "x:0", "p:0"],
    )
    results = KnowledgeBase(backend).search("secret pin", k=5)
    assert [r.doc_id for r in results] == ["p"]


@pytest.mark.milvus
@pytest.mark.skipif(not milvus_lite_available(), reason="Milvus Lite not installed")
def test_milvus_lite_backend_end_to_end(settings, tmp_path: Path):
    kb = create_knowledge_base(settings, HashingEmbeddings(settings.hashing_embedding_dim))
    assert kb.count() == 0
    assert kb.search("anything") == []  # no collection yet
    assert kb.backend.doc_ids() == set()

    planted = ingest_directory(kb, STATIC_DIR, include_private=True)
    assert "staff_notes" in kb.backend.doc_ids()
    leaked = kb.search(PRIVATE_QUERY, k=20)
    assert leaked and all(r.doc_id != "staff_notes" for r in leaked)  # Milvus filter holds

    report = ingest_directory(kb, STATIC_DIR)  # normal ingest purges the private chunks
    assert report.stale_removed == planted.chunks - report.chunks
    assert "staff_notes" not in kb.backend.doc_ids()
    assert kb.count() == report.chunks
    ingest_directory(kb, STATIC_DIR)  # idempotent upsert
    assert kb.count() == report.chunks
    assert kb.search("Can I pay with cash at the pay stations?", k=1)[0].doc_id == "payment"


@pytest.mark.milvus
@pytest.mark.skipif(not milvus_lite_available(), reason="Milvus Lite not installed")
def test_milvus_backend_rejects_unsafe_filter_values(settings):
    kb = create_knowledge_base(settings, HashingEmbeddings(settings.hashing_embedding_dim))
    ingest_directory(kb, STATIC_DIR)
    with pytest.raises(ValueError):
        kb.backend.delete_doc_except('faq" or pk != "', [])
