from pathlib import Path

import pytest

from parking_bot.ingest import (
    DocumentFormatError,
    chunk_id,
    ingest_directory,
    load_documents,
    parse_markdown,
    split_document,
)
from parking_bot.llm import HashingEmbeddings
from parking_bot.vectorstore import InMemoryBackend, KnowledgeBase
from tests.conftest import STATIC_DIR

DOC = """---
doc_id: sample
title: Sample doc
category: faq
sensitivity: public
---
# Sample

{body}
"""


def _write(directory: Path, name: str, body: str) -> None:
    (directory / name).write_text(DOC.format(body=body), encoding="utf-8")


def test_parse_markdown_reads_front_matter():
    doc = parse_markdown(DOC.format(body="Hello"), "sample.md")
    assert doc.metadata == {
        "doc_id": "sample",
        "title": "Sample doc",
        "category": "faq",
        "sensitivity": "public",
        "source": "sample.md",
    }
    assert doc.page_content.endswith("Hello")


@pytest.mark.parametrize(
    "text",
    [
        "# no front matter",
        "---\ndoc_id: x\n---\nbody",  # missing keys
        DOC.replace("public", "secret"),  # bad sensitivity
        DOC.replace("doc_id: sample", "doc_id: Bad Id!"),
    ],
)
def test_parse_markdown_rejects_malformed_documents(text):
    with pytest.raises(DocumentFormatError):
        parse_markdown(text.format(body="x"))


def test_shipped_corpus_is_valid_and_has_one_private_doc():
    docs = load_documents(STATIC_DIR)
    assert len(docs) >= 6
    private = [d.metadata["doc_id"] for d in docs if d.metadata["sensitivity"] == "private"]
    assert private == ["staff_notes"]


def test_chunks_have_deterministic_ids_and_title_prefix():
    doc = parse_markdown(DOC.format(body="word " * 300))
    first = split_document(doc, chunk_size=200, chunk_overlap=20)
    second = split_document(doc, chunk_size=200, chunk_overlap=20)
    assert [cid for cid, _ in first] == [cid for cid, _ in second]
    assert len(first) > 1
    assert all(d.page_content.startswith("Sample doc\n") for _, d in first)
    assert chunk_id("a", 1, "x") != chunk_id("a", 1, "y")


def test_ingest_is_idempotent_and_removes_stale_chunks(tmp_path: Path):
    _write(tmp_path, "sample.md", "Long paragraph about parking. " * 60)
    kb = KnowledgeBase(InMemoryBackend(HashingEmbeddings(64)))
    first = ingest_directory(kb, tmp_path, chunk_size=200, chunk_overlap=20)
    count = kb.count()
    again = ingest_directory(kb, tmp_path, chunk_size=200, chunk_overlap=20)
    assert kb.count() == count == first.chunks == again.chunks
    assert again.stale_removed == 0

    _write(tmp_path, "sample.md", "Now a short document.")
    shrunk = ingest_directory(kb, tmp_path, chunk_size=200, chunk_overlap=20)
    assert kb.count() == shrunk.chunks == 1
    assert shrunk.stale_removed == count


def test_load_documents_requires_files(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


def test_private_documents_are_skipped_and_purged(tmp_path: Path):
    _write(tmp_path, "sample.md", "Public text.")
    (tmp_path / "secret.md").write_text(
        DOC.format(body="PIN 4471")
        .replace("doc_id: sample", "doc_id: secret")
        .replace("public", "private"),
        encoding="utf-8",
    )
    kb = KnowledgeBase(InMemoryBackend(HashingEmbeddings(64)))
    ingest_directory(kb, tmp_path, include_private=True)  # e.g. an old, unsafe ingest
    assert kb.backend.doc_ids() == {"sample", "secret"}
    report = ingest_directory(kb, tmp_path)
    assert report.private_documents == 1 and report.stale_removed == 1
    assert kb.backend.doc_ids() == {"sample"}


def test_deleted_documents_are_removed_from_the_store(tmp_path: Path):
    _write(tmp_path, "sample.md", "Public text.")
    (tmp_path / "other.md").write_text(
        DOC.format(body="More").replace("doc_id: sample", "doc_id: other"), encoding="utf-8"
    )
    kb = KnowledgeBase(InMemoryBackend(HashingEmbeddings(64)))
    ingest_directory(kb, tmp_path)
    assert kb.backend.doc_ids() == {"sample", "other"}
    (tmp_path / "other.md").unlink()
    report = ingest_directory(kb, tmp_path)
    assert report.stale_removed == 1
    assert kb.backend.doc_ids() == {"sample"}
