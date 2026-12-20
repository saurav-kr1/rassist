import os

import pytest

pytest.importorskip("pymupdf")

from rag_helpers import FakeEmbedder, make_pdf

from lattice.ingest.indexer import index_documents
from lattice.ingest.sources import FolderSource
from lattice.store.db import Store
from lattice.store.vectors import MemoryVectorStore

TEXT = "Immersion cooling kept the LFP pack below 40 C during fast charging. " * 8


def run(folder, store, vectors):
    return index_documents(FolderSource(folder).documents(), store, vectors, FakeEmbedder(), source="folder")


def test_incremental_indexing(tmp_path):
    folder = tmp_path / "papers"
    a = make_pdf(folder / "a.pdf", [{"left": TEXT}, {"left": "Cycle life was 1800 cycles. " * 10}])
    make_pdf(folder / "sub" / "b.pdf", [{"left": TEXT}])
    store, vectors = Store(tmp_path / "i.db"), MemoryVectorStore()

    first = run(folder, store, vectors)
    assert len(first.added) == 2 and first.chunks > 0 and not first.failed

    second = run(folder, store, vectors)                      # nothing changed: nothing re-indexed
    assert len(second.unchanged) == 2 and not second.added and second.chunks == 0

    make_pdf(a, [{"left": "Now the paper talks about air cooling only. " * 10}])
    os.utime(a, ns=(1, 1))                                     # make sure the version changes
    third = run(folder, store, vectors)
    assert len(third.updated) == 1 and len(third.unchanged) == 1
    assert store.keyword_search("air cooling")

    (folder / "sub" / "b.pdf").unlink()
    fourth = run(folder, store, vectors)
    assert len(fourth.removed) == 1 and len(store.doc_ids()) == 1


def test_bad_pdf_is_reported_not_fatal(tmp_path):
    folder = tmp_path / "papers"
    make_pdf(folder / "good.pdf", [{"left": TEXT}])
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    report = run(folder, Store(tmp_path / "i.db"), MemoryVectorStore())
    assert len(report.added) == 1 and len(report.failed) == 1
