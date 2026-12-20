import numpy as np
import pytest

from lattice.store.vectors import MemoryVectorStore


def check_store(store):
    store.add("a", ["a1", "a2"], np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
    store.add("b", ["b1"], np.array([[0.9, 0.1, 0]], dtype=np.float32))
    assert [cid for cid, _ in store.search(np.array([1, 0, 0]), 3)][:2] == ["a1", "b1"]
    assert [cid for cid, _ in store.search(np.array([1, 0, 0]), 3, doc_id="b")] == ["b1"]
    store.delete("a")
    assert [cid for cid, _ in store.search(np.array([1, 0, 0]), 3)] == ["b1"]


def test_memory_store():
    check_store(MemoryVectorStore())


def test_lance_store(tmp_path):
    pytest.importorskip("lancedb")
    from lattice.store.vectors import LanceVectorStore

    check_store(LanceVectorStore(tmp_path / "lance", dim=3))
    reopened = LanceVectorStore(tmp_path / "lance", dim=3)      # data survives a restart
    assert [cid for cid, _ in reopened.search(np.array([1, 0, 0]), 3)] == ["b1"]
