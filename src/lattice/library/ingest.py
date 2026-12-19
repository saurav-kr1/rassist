import datetime
import json
import pathlib
import re
import sqlite3
import sys
import urllib.request

import lancedb
import pymupdf
from sentence_transformers import SentenceTransformer

from lattice.library.chunker import chunk_paper
from lattice.library.extract import page_blocks
from lattice.library.extract import SYMBOL_MAP

MATH_FONTS = ("CMEX", "CMSY", "CMMI", "SourceSansRoman")   # maths fonts + MDPI's "check for updates" badge


API = "http://localhost:23119/api/users/0"
COLLECTION = "K2EWYU46"
STORAGE = pathlib.Path.home() / "Zotero" / "storage"
DB_PATH = pathlib.Path("data/index/lattice.db")
LANCE_PATH = "data/index/lancedb"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    item_key TEXT PRIMARY KEY, title TEXT, year INTEGER,
    pdf_path TEXT, n_pages INTEGER, warnings TEXT, ingested_at TEXT);
CREATE TABLE IF NOT EXISTS pages (
    item_key TEXT, page_no INTEGER, text TEXT,
    PRIMARY KEY (item_key, page_no));
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, item_key TEXT, pages TEXT,
    is_bridge INTEGER, text TEXT, bboxes TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
    USING fts5(text, chunk_id UNINDEXED, item_key UNINDEXED);
"""


# ---------- 1. Read the collection from Zotero ----------

def zotero_papers(collection):
    """One dict per PDF in the collection: item key, title, year, PDF path."""
    url = f"{API}/collections/{collection}/items?limit=100"
    items = json.loads(urllib.request.urlopen(url).read())
    meta = {i["key"]: i["data"] for i in items if i["data"]["itemType"] != "attachment"}
    papers = []
    for i in items:
        d = i["data"]
        if d["itemType"] != "attachment" or d.get("contentType") != "application/pdf":
            continue
        parent = meta.get(d.get("parentItem"), {})
        year = re.search(r"\d{4}", parent.get("date", ""))
        papers.append({
            "item_key": d.get("parentItem") or d["key"],
            "title": parent.get("title", d.get("filename", "")),
            "year": int(year.group()) if year else None,
            "pdf_path": str(STORAGE / d["key"] / d["filename"]),
        })
    return papers

def unknown_hidden(doc):
    """Count hidden characters that no SYMBOL_MAP entry handles, by font."""
    unknown = {}
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for s in line["spans"]:
                    known = SYMBOL_MAP.get(s["font"], {})
                    if s["font"].startswith(MATH_FONTS):
                        continue
                    for ch in s["text"]:
                        if (ord(ch) < 32 or 0xE000 <= ord(ch) <= 0xF8FF) and ch not in known:
                            unknown[s["font"]] = unknown.get(s["font"], 0) + 1
    return unknown

# ---------- 2. Quality check ----------
def quality_report(doc, clean_text):
    """Warnings about extraction problems in one paper."""
    warnings = []
    unknown = {f: n for f, n in unknown_hidden(doc).items() if n > 5}
    if unknown:
        warnings.append(f"unhandled hidden characters {unknown}: run find_symbols.py")
    bare = len(re.findall(r"\b\d+(?:\.\d+)?\s?C\b", clean_text))
    if bare > 10 and "°" not in clean_text:
        warnings.append(f"{bare} values like '45C' but no degree signs")
    if len(clean_text.split()) < 500:
        warnings.append("very little text: maybe a scanned PDF")
    return warnings

# ---------- 3. Process and store one paper ----------

def ingest_paper(conn, table, model, paper):
    key = paper["item_key"]
    doc = pymupdf.open(paper["pdf_path"])

    page_texts = [" ".join(b["text"] for b in page_blocks(p)) for p in doc]
    chunks = chunk_paper(doc)
    warnings = quality_report(doc, " ".join(page_texts))

    # remove this paper's old rows, so re-running never creates duplicates
    for t in ("papers", "pages", "chunks", "chunks_fts"):
        conn.execute(f"DELETE FROM {t} WHERE item_key = ?", (key,))

    conn.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?, ?)",
                 (key, paper["title"], paper["year"], paper["pdf_path"], len(doc),
                  "; ".join(warnings), datetime.datetime.now().isoformat(timespec="seconds")))
    conn.executemany("INSERT INTO pages VALUES (?, ?, ?)",
                     [(key, i, t) for i, t in enumerate(page_texts, start=1)])

    rows = []
    for c in chunks:
        cid = f"{key}:{c['id']}"
        boxes = [[p, [round(v, 1) for v in box]] for p, box in c["bboxes"]]
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                     (cid, key, json.dumps(c["pages"]), int(c["bridge"]), c["text"], json.dumps(boxes)))
        conn.execute("INSERT INTO chunks_fts (text, chunk_id, item_key) VALUES (?, ?, ?)",
                     (c["text"], cid, key))
        rows.append({"chunk_id": cid, "item_key": key})
    conn.commit()

    # embeddings into LanceDB
    vectors = model.encode([c["text"] for c in chunks], batch_size=32, normalize_embeddings=True)
    for r, v in zip(rows, vectors):
        r["vector"] = v.tolist()
    table.delete(f"item_key = '{key}'")
    table.add(rows)

    bridges = sum(c["bridge"] for c in chunks)
    print(f"{key}  {len(doc):2d} pages  {len(chunks):3d} chunks ({bridges} bridges)  {paper['title'][:45]}")
    for w in warnings:
        print(f"         WARNING: {w}")


# ---------- 4. Run for the whole collection ----------

if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None          # optional: one item key, to re-ingest a single paper
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)

    model = SentenceTransformer(EMBED_MODEL)
    db = lancedb.connect(LANCE_PATH)
    if db.table_exists(["chunks"]):        # the name goes inside a list   # was: "chunks" in db.table_names()
        table = db.open_table("chunks")
    else:
        dim = model.get_embedding_dimension()           # was: get_sentence_embedding_dimension()
        table = db.create_table("chunks", data=[{"chunk_id": "_", "item_key": "_", "vector": [0.0] * dim}])
        table.delete("item_key = '_'")

    papers = zotero_papers(COLLECTION)
    for paper in papers:
        if only and paper["item_key"] != only:
            continue
        ingest_paper(conn, table, model, paper)
    print(f"\nDone: {len(papers)} papers in the collection.")