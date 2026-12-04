"""Static knowledge ingestion: load markdown -> chunk -> embed -> idempotent upsert.

Each markdown file starts with a small front-matter block::

    ---
    doc_id: faq
    title: Frequently asked questions
    category: faq
    sensitivity: public
    ---

Chunk IDs are derived from ``doc_id``, chunk position and a content hash, so
re-running ingestion upserts identical rows and removes chunks that no longer
exist (e.g. after a document was shortened or its file was deleted).

Documents tagged ``sensitivity: private`` are *not* embedded: they never leave the
machine (no call to the embedding provider) and cannot be retrieved. Chunks of a
private document left over from an older ingest are deleted.

The front-matter parser is deliberately minimal: one ``key: value`` per line, no
quoting or lists.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from parking_bot.vectorstore import PRIVATE, PUBLIC, KnowledgeBase

logger = logging.getLogger(__name__)

REQUIRED_KEYS = ("doc_id", "title", "category", "sensitivity")
_FRONT_MATTER = re.compile(r"\A---\s*\n(?P<meta>.*?)\n---\s*\n(?P<body>.*)\Z", re.DOTALL)
_DOC_ID = re.compile(r"^[a-z0-9_\-]+$")


class DocumentFormatError(ValueError):
    """Raised for malformed knowledge documents."""


@dataclass(frozen=True, slots=True)
class IngestReport:
    documents: int
    chunks: int
    stale_removed: int
    #: private documents found on disk and skipped (not embedded, not stored)
    private_documents: int


def parse_markdown(text: str, source: str = "<memory>") -> Document:
    """Parse front matter + body into a LangChain ``Document``."""
    match = _FRONT_MATTER.match(text)
    if not match:
        raise DocumentFormatError(f"{source}: missing front matter block")
    metadata: dict[str, str] = {}
    for line in match["meta"].splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise DocumentFormatError(f"{source}: invalid front matter line {line!r}")
        metadata[key.strip()] = value.strip()

    missing = [k for k in REQUIRED_KEYS if not metadata.get(k)]
    if missing:
        raise DocumentFormatError(f"{source}: missing keys {missing}")
    if not _DOC_ID.match(metadata["doc_id"]):
        raise DocumentFormatError(f"{source}: invalid doc_id {metadata['doc_id']!r}")
    if metadata["sensitivity"] not in {PUBLIC, PRIVATE}:
        raise DocumentFormatError(f"{source}: sensitivity must be '{PUBLIC}' or '{PRIVATE}'")

    metadata = {k: metadata[k] for k in REQUIRED_KEYS} | {"source": Path(source).name}
    return Document(page_content=match["body"].strip(), metadata=metadata)


def load_documents(directory: Path) -> list[Document]:
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No markdown documents found in {directory}")
    docs = [parse_markdown(p.read_text(encoding="utf-8"), str(p)) for p in paths]
    ids = [d.metadata["doc_id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise DocumentFormatError(f"Duplicate doc_id values in {directory}")
    return docs


def chunk_id(doc_id: str, index: int, content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}:{index:03d}:{digest}"


def split_document(
    document: Document, *, chunk_size: int = 500, chunk_overlap: int = 50
) -> list[tuple[str, Document]]:
    """Split one document; every chunk is prefixed with the document title.

    The title prefix ("contextual chunk header") noticeably helps retrieval for
    short chunks that do not repeat the topic.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n\n", "\n", ". ", " ", ""],
    )
    title = document.metadata["title"]
    result: list[tuple[str, Document]] = []
    for index, piece in enumerate(splitter.split_text(document.page_content)):
        content = f"{title}\n{piece.strip()}"
        meta = dict(document.metadata) | {"chunk_index": index}
        cid = chunk_id(document.metadata["doc_id"], index, content)
        result.append((cid, Document(page_content=content, metadata=meta)))
    return result


def ingest_directory(
    knowledge_base: KnowledgeBase,
    directory: Path,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    include_private: bool = False,
) -> IngestReport:
    """Ingest all markdown files in ``directory`` (idempotent).

    ``include_private=True`` exists only so tests can prove that the retrieval filter
    holds even if private chunks end up in the collection.
    """
    documents = load_documents(directory)
    backend = knowledge_base.backend
    total_chunks = 0
    stale_removed = 0
    private_docs = 0
    for document in documents:
        doc_id = document.metadata["doc_id"]
        if document.metadata["sensitivity"] == PRIVATE:
            private_docs += 1
            if not include_private:
                stale_removed += backend.delete_doc_except(doc_id, [])
                logger.info("Skipped private document %s (not embedded)", doc_id)
                continue
        pairs = split_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        ids = [cid for cid, _ in pairs]
        backend.upsert([doc for _, doc in pairs], ids)
        stale_removed += backend.delete_doc_except(doc_id, ids)
        total_chunks += len(pairs)
        logger.info("Ingested %s (%d chunks)", doc_id, len(pairs))

    on_disk = {d.metadata["doc_id"] for d in documents}
    for orphan in sorted(backend.doc_ids() - on_disk):  # markdown file was deleted
        stale_removed += backend.delete_doc_except(orphan, [])
        logger.info("Removed chunks of deleted document %s", orphan)

    return IngestReport(
        documents=len(documents),
        chunks=total_chunks,
        stale_removed=stale_removed,
        private_documents=private_docs,
    )
