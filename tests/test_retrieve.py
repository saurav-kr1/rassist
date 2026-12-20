from rag_helpers import FakeEmbedder, FakeReranker
from test_store import save

from lattice.matrix.schema import BATTERY_COLUMNS
from lattice.retrieve.hybrid import Retriever, rrf
from lattice.retrieve.per_cell import column_query, find_evidence
from lattice.store.db import Store
from lattice.store.vectors import MemoryVectorStore


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = dict(rrf([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] == fused["b"] > fused["c"] == fused["d"]
    assert abs(fused["a"] - (1 / 61 + 1 / 62)) < 1e-12


def build(tmp_path):
    store, emb, vec = Store(tmp_path / "i.db"), FakeEmbedder(), MemoryVectorStore()
    docs = {
        "a": ["Immersion cooling kept LFP cells below 40 C.", "Cycle life reached 1800 cycles at 45 C."],
        "b": ["Air cooling of NMC modules was tested at 25 C.", "The pack weighed 12 kg."],
    }
    for doc_id, pages in docs.items():
        chunks = save(store, doc_id, pages)
        vec.add(doc_id, [c.chunk_id for c in chunks], emb.embed_passages([c.text for c in chunks]))
    return Retriever(store, emb, vec, FakeReranker())


def test_modes_find_the_right_passage(tmp_path):
    r = build(tmp_path)
    for mode in ("keyword", "vector", "hybrid"):
        top = r.search("cycle life cycles", k=2, mode=mode)[0]
        assert top.chunk.chunk_id == "a:p2:c0", mode
    hit = r.search("cycle life cycles", mode="hybrid")[0]
    assert hit.keyword_rank == 1 and hit.vector_rank == 1


def test_doc_filter_and_rerank(tmp_path):
    r = build(tmp_path)
    hits = r.search("cooling", k=5, doc_id="b", rerank=True)
    assert hits and all(h.chunk.doc_id == "b" for h in hits) and hits[0].reranked


def test_per_cell_query_and_evidence(tmp_path):
    r = build(tmp_path)
    cycle = BATTERY_COLUMNS[3]
    assert "cycles" in column_query(cycle)
    hits = find_evidence(r, "a", cycle, k=1)
    assert hits[0].chunk.chunk_id == "a:p2:c0"
