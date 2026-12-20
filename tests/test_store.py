from lattice.ingest.chunker import chunk_pages
from lattice.ingest.models import Block, Document, ParsedPage, ParsedPdf
from lattice.ingest.pages import build_pages
from lattice.store.db import Store, fts_query


def save(store, doc_id, texts, version="1"):
    parsed = ParsedPdf(pages=[ParsedPage(page_no=i, blocks=[Block(text=t, bbox=(0, 0, 1, 1), col="left")])
                              for i, t in enumerate(texts, start=1)])
    pages = build_pages(parsed)
    chunks = chunk_pages(doc_id, pages)
    doc = Document(doc_id=doc_id, path="x.pdf", title=f"Paper {doc_id}", source="folder", version=version)
    store.save_document(doc, parsed, pages, chunks)
    return chunks


def test_save_search_and_filter(tmp_path):
    store = Store(tmp_path / "i.db")
    save(store, "a", ["Immersion cooling of LFP cells.", "Cycle life reached 1800 cycles."])
    save(store, "b", ["Air cooling of NMC cells kept them at 35 C."])
    hits = store.keyword_search("immersion cooling")
    assert hits[0][0] == "a:p1:c0"
    assert all(cid.startswith("b:") for cid, _ in store.keyword_search("cooling", doc_id="b"))
    assert store.version_of("a") == "1" and store.doc_ids() == {"a", "b"}
    assert store.pages("a")[1].norm_text == "Cycle life reached 1800 cycles."


def test_resave_replaces_and_delete_removes(tmp_path):
    store = Store(tmp_path / "i.db")
    save(store, "a", ["old text about air cooling"])
    save(store, "a", ["new text about immersion"], version="2")
    assert store.keyword_search("air") == []
    assert store.version_of("a") == "2"
    store.delete_document("a")
    assert store.doc_ids() == set() and store.keyword_search("immersion") == []


def test_fts_query_is_safe_for_odd_input():
    assert fts_query('What is "LFP" cycle-life (80%)?') == '"lfp" OR "cycle" OR "life" OR "80"'
    assert fts_query("the of and") == ""
