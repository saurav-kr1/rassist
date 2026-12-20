"""Vector stores: LanceDB on disk for real use, a small in-memory one for tests."""

from pathlib import Path
from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    def add(self, doc_id: str, chunk_ids: list[str], vectors: np.ndarray) -> None: ...
    def delete(self, doc_id: str) -> None: ...
    def search(self, vector: np.ndarray, k: int, doc_id: str | None = None) -> list[tuple[str, float]]: ...


def _unit(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(norms == 0, 1, norms)


class MemoryVectorStore:
    """Exact (brute-force) cosine search with NumPy. Fine for tests and a few thousand chunks."""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[list[str], np.ndarray]] = {}

    def add(self, doc_id, chunk_ids, vectors) -> None:
        self._rows[doc_id] = (list(chunk_ids), _unit(np.asarray(vectors, dtype=np.float32)))

    def delete(self, doc_id) -> None:
        self._rows.pop(doc_id, None)

    def search(self, vector, k, doc_id=None):
        q = _unit(np.asarray(vector, dtype=np.float32))
        hits = []
        for d, (ids, matrix) in self._rows.items():
            if doc_id is None or d == doc_id:
                hits += zip(ids, (matrix @ q).tolist())
        return sorted(hits, key=lambda h: h[1], reverse=True)[:k]


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class LanceVectorStore:
    """Vectors in LanceDB, next to the SQLite index. Search can be limited to one document."""

    TABLE = "chunks"

    def __init__(self, path: Path, dim: int) -> None:
        import lancedb                                   # optional dependency: pip install -e ".[rag]"
        import pyarrow as pa

        self._db = lancedb.connect(str(path))
        try:
            self._table = self._db.open_table(self.TABLE)
        except Exception:                                # first run: the table doesn't exist yet
            schema = pa.schema([
                pa.field("chunk_id", pa.string()),
                pa.field("doc_id", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), dim)),
            ])
            self._table = self._db.create_table(self.TABLE, schema=schema)

    def add(self, doc_id, chunk_ids, vectors) -> None:
        vectors = _unit(np.asarray(vectors, dtype=np.float32))
        self._table.add([{"chunk_id": c, "doc_id": doc_id, "vector": v.tolist()}
                         for c, v in zip(chunk_ids, vectors)])

    def delete(self, doc_id) -> None:
        self._table.delete(f"doc_id = {_sql_string(doc_id)}")

    def search(self, vector, k, doc_id=None):
        query = self._table.search(_unit(np.asarray(vector, dtype=np.float32)).tolist())
        query = query.distance_type("cosine").limit(k)
        if doc_id is not None:
            query = query.where(f"doc_id = {_sql_string(doc_id)}", prefilter=True)
        return [(row["chunk_id"], 1.0 - row["_distance"]) for row in query.to_list()]
