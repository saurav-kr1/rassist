"""Command-line commands for the RAG engine: index, docs, retrieve, ask, extract, eval."""

import argparse
import csv
import time
from pathlib import Path

from lattice.config import Settings
from lattice.errors import LatticeError

COMMANDS = ("index", "docs", "retrieve", "ask", "extract", "eval")


def add_commands(commands) -> None:
    p = commands.add_parser("index", help="index PDFs from a folder or Zotero (only new/changed files)")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--folder", type=Path, help="folder of PDFs (default: data/papers)")
    where.add_argument("--zotero", action="store_true", help="read PDFs from Zotero desktop")
    p.add_argument("--collection", help="Zotero collection key (default: ZOTERO_COLLECTION or whole library)")

    commands.add_parser("docs", help="list indexed documents and their ids")

    p = commands.add_parser("retrieve", help="show the passages a question retrieves")
    p.add_argument("query")
    p.add_argument("--mode", choices=["keyword", "vector", "hybrid"], default="hybrid")
    p.add_argument("--rerank", action="store_true", help="rerank with the cross-encoder")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--doc", help="search inside one document id only")

    p = commands.add_parser("ask", help="answer a question from the indexed papers, with citations")
    p.add_argument("question")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--no-rerank", action="store_true")

    p = commands.add_parser("extract", help="fill matrix cells (value, quote, page) and check the quotes")
    p.add_argument("--doc", help="one document id (default: every indexed document)")
    p.add_argument("--columns", default="battery", help="column set (default: battery)")
    p.add_argument("--csv", type=Path, help="also write the cells to this CSV file")

    p = commands.add_parser("eval", help="measure retrieval on a questions file (JSON lines)")
    p.add_argument("questions", type=Path)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--no-rerank", action="store_true", help="skip the slower rerank setting")


def run(args: argparse.Namespace, settings: Settings) -> None:
    try:
        {"index": run_index, "docs": run_docs, "retrieve": run_retrieve, "ask": run_ask,
         "extract": run_extract, "eval": run_eval}[args.command](args, settings)
    except LatticeError as error:
        print(f"Error: {error}")
        raise SystemExit(1)


def run_index(args, settings: Settings) -> None:
    from lattice import rag
    from lattice.ingest.indexer import index_documents
    from lattice.ingest.sources import FolderSource, ZoteroSource

    if args.zotero:
        source = ZoteroSource(settings.zotero_local_url, settings.zotero_storage,
                              args.collection or settings.zotero_collection)
    else:
        source = FolderSource(args.folder or settings.papers_dir)
    docs = source.documents()
    print(f"Found {len(docs)} PDFs ({source.name}). Loading the embedding model...")

    store = rag.open_store(settings)
    embedder = rag.load_embedder(settings)
    vectors = rag.open_vectors(settings, embedder.dim)
    started = time.perf_counter()
    report = index_documents(docs, store, vectors, embedder, source=source.name,
                             max_tokens=settings.chunk_tokens, overlap=settings.chunk_overlap_tokens)
    print(f"Added {len(report.added)}, updated {len(report.updated)}, unchanged {len(report.unchanged)}, "
          f"removed {len(report.removed)}, failed {len(report.failed)}; "
          f"{report.chunks} new chunks in {time.perf_counter() - started:.1f} s")
    for doc_id, problems in report.warnings.items():
        for w in problems:
            print(f"  warning {doc_id}: {w}")
    for doc_id, error in report.failed.items():
        print(f"  failed  {doc_id}: {error}")


def run_docs(args, settings: Settings) -> None:
    from lattice import rag

    docs = rag.open_store(settings).documents()
    if not docs:
        print("Nothing indexed yet. Run: lattice index --folder data/papers")
        return
    for d in docs:
        flag = "  [needs OCR]" if d["needs_ocr"] else ""
        print(f"{d['doc_id']:14s} {d['n_pages']:3d} p {d['n_chunks']:4d} chunks  {d['title'][:70]}{flag}")


def run_retrieve(args, settings: Settings) -> None:
    from lattice import rag

    retriever = rag.make_retriever(settings, rerank=args.rerank)
    started = time.perf_counter()
    hits = retriever.search(args.query, k=args.k, mode=args.mode, rerank=args.rerank, doc_id=args.doc)
    elapsed = time.perf_counter() - started
    for n, h in enumerate(hits, start=1):
        title = (retriever.store.document(h.chunk.doc_id) or {}).get("title", h.chunk.doc_id)
        ranks = f"kw#{h.keyword_rank or '-'} vec#{h.vector_rank or '-'}"
        print(f"{n}. {title[:60]} | p.{h.chunk.page_no} {h.chunk.section or ''} | {ranks} | score {h.score:.3f}")
        print(f"   {h.chunk.text[:220]}...")
    print(f"\n{len(hits)} passages in {elapsed:.2f} s ({args.mode}{' + rerank' if args.rerank else ''})")


def run_ask(args, settings: Settings) -> None:
    from lattice import rag
    from lattice.answer.answer import answer_question
    from lattice.llm.ollama import OllamaLLM

    retriever = rag.make_retriever(settings, rerank=not args.no_rerank)
    with OllamaLLM() as llm:
        answer = answer_question(args.question, retriever, retriever.store, llm,
                                 k=args.k, rerank=not args.no_rerank)
    print(answer.text)
    shown = [s for s in answer.sources if s.n in answer.cited] or answer.sources
    if shown:
        print("\nSources:")
        for s in shown:
            print(f"  [{s.n}] {s.title[:70]}, page {s.page_no}")
    if answer.removed_citations:
        print(f"\n(removed citations to passages that were never given: {answer.removed_citations})")


def run_extract(args, settings: Settings) -> None:
    from lattice import rag
    from lattice.llm.ollama import OllamaLLM
    from lattice.matrix.extract import extract_cell
    from lattice.matrix.schema import COLUMN_SETS

    columns = COLUMN_SETS.get(args.columns)
    if columns is None:
        raise LatticeError(f"Unknown column set {args.columns!r}. Known: {', '.join(COLUMN_SETS)}")
    retriever = rag.make_retriever(settings, rerank=True)
    store = retriever.store
    doc_ids = [args.doc] if args.doc else [d["doc_id"] for d in store.documents()]

    rows = []
    with OllamaLLM() as llm:
        for doc_id in doc_ids:
            title = (store.document(doc_id) or {}).get("title", doc_id)
            print(f"\n{title[:80]} ({doc_id})")
            for column in columns:
                cell = extract_cell(llm, retriever, store, doc_id, column)
                a = cell.answer
                value = "not reported" if cell.status == "not_reported" else f"{a.value} {a.unit or ''}".strip()
                reason = f" ({cell.check.reason})" if cell.check and not cell.check.passed else ""
                print(f"  {column.name:24s} {value:28s} {cell.status}{reason}  p.{a.page or '-'}")
                rows.append({"doc_id": doc_id, "title": title, "column": column.name, "value": a.value,
                             "unit": a.unit, "condition": a.condition, "quote": a.quote, "page": a.page,
                             "status": cell.status, "check": cell.check.reason if cell.check else "",
                             "evidence": " ".join(cell.evidence)})
    if args.csv and rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: Excel keeps °C
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} cells to {args.csv}")


def run_eval(args, settings: Settings) -> None:
    from lattice import rag
    from lattice.evaluation import evaluate, load_questions, markdown_table

    questions = load_questions(args.questions)
    retriever = rag.make_retriever(settings, rerank=not args.no_rerank)
    settings_to_run = [("keyword", False), ("vector", False), ("hybrid", False)]
    if not args.no_rerank:
        settings_to_run.append(("hybrid", True))
    results = [evaluate(retriever, questions, mode=m, rerank=r, k=args.k) for m, r in settings_to_run]
    print(markdown_table(results))
