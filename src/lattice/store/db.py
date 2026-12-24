"""SQLite store: documents, page texts (raw + normalised + map), chunks, and an FTS5 keyword index."""

import datetime
import json
import re
import sqlite3
from pathlib import Path

from lattice.ingest.models import Chunk, Document, PageText, ParsedPdf

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, source TEXT, title TEXT, year INTEGER, path TEXT,
    parent_key TEXT, version TEXT, n_pages INTEGER, n_chunks INTEGER,
    needs_ocr INTEGER, warnings TEXT, indexed_at TEXT);
CREATE TABLE IF NOT EXISTS pages (
    doc_id TEXT, page_no INTEGER, raw_text TEXT, norm_text TEXT, norm_to_raw TEXT,
    PRIMARY KEY (doc_id, page_no));
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT, page_no INTEGER, section TEXT,
    start_pos INTEGER, end_pos INTEGER, n_tokens INTEGER, text TEXT, bboxes TEXT);
CREATE INDEX IF NOT EXISTS chunks_by_doc ON chunks (doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, chunk_id UNINDEXED, doc_id UNINDEXED, tokenize = 'porter unicode61');
"""

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is", "are", "was", "were",
    "be", "by", "with", "what", "which", "how", "did", "does", "do", "that", "this", "from", "as",
}


def fts_query(text: str) -> str:
    """User text -> a safe FTS5 query: each word quoted, joined with OR (BM25 ranks the matches)."""
    words = [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


class Store:
    def __init__(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    # ---------- writing ----------

    def save_document(self, doc: Document, parsed: ParsedPdf, pages: list[PageText],
                      chunks: list[Chunk]) -> None:
        """Replace everything stored for this document, in one transaction."""
        with self._db:
            self._delete(doc.doc_id)
            self._db.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (doc.doc_id, doc.source, doc.title, doc.year, str(doc.path), doc.parent_key,
                 doc.version, len(pages), len(chunks), int(parsed.needs_ocr),
                 json.dumps(parsed.warnings),
                 datetime.datetime.now().isoformat(timespec="seconds")))
            self._db.executemany(
                "INSERT INTO pages VALUES (?,?,?,?,?)",
                [(doc.doc_id, p.page_no, p.raw_text, p.norm_text, json.dumps(p.norm_to_raw))
                 for p in pages])
            self._db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                [(c.chunk_id, c.doc_id, c.page_no, c.section, c.start, c.end, c.n_tokens, c.text,
                  json.dumps(c.bboxes)) for c in chunks])
            self._db.executemany(
                "INSERT INTO chunks_fts (text, chunk_id, doc_id) VALUES (?,?,?)",
                [(c.text, c.chunk_id, c.doc_id) for c in chunks])

    def delete_document(self, doc_id: str) -> None:
        with self._db:
            self._delete(doc_id)

    def _delete(self, doc_id: str) -> None:
        for table in ("documents", "pages", "chunks", "chunks_fts"):
            self._db.execute(f"DELETE FROM {table} WHERE doc_id = ?", (doc_id,))

    # ---------- reading ----------

    def version_of(self, doc_id: str) -> str | None:
        row = self._db.execute("SELECT version FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return row["version"] if row else None

    def doc_ids(self, source: str | None = None) -> set[str]:
        sql, args = "SELECT doc_id FROM documents", ()
        if source:
            sql, args = sql + " WHERE source = ?", (source,)
        return {r["doc_id"] for r in self._db.execute(sql, args)}

    def documents(self) -> list[dict]:
        rows = self._db.execute("SELECT * FROM documents ORDER BY title").fetchall()
        return [dict(r) | {"warnings": json.loads(r["warnings"])} for r in rows]

    def document(self, doc_id: str) -> dict | None:
        row = self._db.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        marks = ",".join("?" * len(chunk_ids))
        rows = self._db.execute(f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", chunk_ids)
        return {r["chunk_id"]: Chunk(
            chunk_id=r["chunk_id"], doc_id=r["doc_id"], page_no=r["page_no"], section=r["section"],
            start=r["start_pos"], end=r["end_pos"], text=r["text"], n_tokens=r["n_tokens"],
            bboxes=[tuple(b) for b in json.loads(r["bboxes"])]) for r in rows}

    def bridges(self, doc_id: str) -> list[Chunk]:
        """The document's bridge chunks: sentences that run from one page onto the next."""
        rows = self._db.execute(
            "SELECT chunk_id FROM chunks WHERE doc_id = ? AND chunk_id LIKE '%:b' ORDER BY page_no", (doc_id,))
        return list(self.chunks([r["chunk_id"] for r in rows]).values())

    def pages(self, doc_id: str) -> list[PageText]:
        rows = self._db.execute(
            "SELECT * FROM pages WHERE doc_id = ? ORDER BY page_no", (doc_id,)).fetchall()
        return [PageText(page_no=r["page_no"], raw_text=r["raw_text"], norm_text=r["norm_text"],
                         norm_to_raw=json.loads(r["norm_to_raw"]), spans=[]) for r in rows]

    def keyword_search(self, query: str, k: int = 30, doc_id: str | None = None) -> list[tuple[str, float]]:
        """BM25 keyword search. Returns (chunk_id, score), best first; higher score = better."""
        match = fts_query(query)
        if not match:
            return []
        sql = "SELECT chunk_id, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ?"
        args: list = [match]
        if doc_id:
            sql += " AND doc_id = ?"
            args.append(doc_id)
        sql += " ORDER BY s LIMIT ?"
        args.append(k)
        return [(r["chunk_id"], -r["s"]) for r in self._db.execute(sql, args)]   # bm25(): lower = better

    def close(self) -> None:
        self._db.close()
