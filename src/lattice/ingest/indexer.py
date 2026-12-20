"""Index documents incrementally: parse, chunk, embed and store only what changed."""

import logging

from pydantic import BaseModel

from lattice.ingest.chunker import chunk_pages
from lattice.ingest.models import Document
from lattice.ingest.pages import build_pages
from lattice.ingest.pdf import parse_pdf
from lattice.retrieve.embed import Embedder
from lattice.store.db import Store
from lattice.store.vectors import VectorStore

logger = logging.getLogger(__name__)


class IndexReport(BaseModel):
    added: list[str] = []
    updated: list[str] = []
    unchanged: list[str] = []
    removed: list[str] = []
    failed: dict[str, str] = {}
    warnings: dict[str, list[str]] = {}
    chunks: int = 0


def index_documents(
    docs: list[Document],
    store: Store,
    vectors: VectorStore,
    embedder: Embedder,
    *,
    source: str,
    max_tokens: int = 400,
    overlap: int = 60,
    remove_missing: bool = True,
) -> IndexReport:
    report = IndexReport()
    seen = set()
    for doc in docs:
        seen.add(doc.doc_id)
        old_version = store.version_of(doc.doc_id)
        if old_version == doc.version:
            report.unchanged.append(doc.doc_id)
            continue
        try:
            parsed = parse_pdf(doc.path)
            pages = build_pages(parsed)
            chunks = chunk_pages(doc.doc_id, pages, embedder.count_tokens, max_tokens, overlap)
            matrix = embedder.embed_passages([c.text for c in chunks])
            vectors.delete(doc.doc_id)
            if chunks:
                vectors.add(doc.doc_id, [c.chunk_id for c in chunks], matrix)
            store.save_document(doc, parsed, pages, chunks)   # written last: a failure above retries next run
        except Exception as error:                            # one bad PDF must not stop the others
            logger.warning("Could not index %s (%s): %s", doc.doc_id, doc.path, error)
            report.failed[doc.doc_id] = f"{type(error).__name__}: {error}"
            continue
        (report.updated if old_version else report.added).append(doc.doc_id)
        report.chunks += len(chunks)
        if parsed.warnings:
            report.warnings[doc.doc_id] = parsed.warnings
        logger.info("Indexed %s: %d pages, %d chunks", doc.title[:60], len(pages), len(chunks))

    if remove_missing:
        for doc_id in store.doc_ids(source) - seen:
            vectors.delete(doc_id)
            store.delete_document(doc_id)
            report.removed.append(doc_id)
    return report
