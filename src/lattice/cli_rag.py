"""Command-line commands for the RAG engine: index, docs, retrieve, ask, columns, extract, eval, web."""

import argparse
import csv
import time
from pathlib import Path

from lattice.config import Settings
from lattice.errors import LatticeError
from lattice.ingest.models import page_label

HIGHLIGHT_DIR = Path("data/out/highlighted")

COMMANDS = ("index", "docs", "retrieve", "ask", "columns", "extract", "eval", "web")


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

    p = commands.add_parser("ask", help="show the exact sentences that answer a question, with pages")
    p.add_argument("question")
    p.add_argument("--k", type=int, default=20, help="search at most this many passages (default: 20)")
    p.add_argument("--no-highlight", action="store_true",
                   help=f"don't save PDF copies with the sentences marked in {HIGHLIGHT_DIR}")

    p = commands.add_parser("columns", help="choose the matrix columns: suggested from a question, plus your own")
    p.add_argument("question", nargs="?", help="the AI suggests columns that answer this")
    p.add_argument("--name", help="column set to create or change (default: my)")
    p.add_argument("--add", action="append", default=[], metavar="COLUMN",
                   help='add your own column: "Name [unit]: what to look for" (repeatable)')
    p.add_argument("--remove", action="append", default=[], metavar="NAME", help="drop a column (repeatable)")

    p = commands.add_parser("extract", help="fill matrix cells with every checked value, its quote and page")
    p.add_argument("--doc", help="one document id (default: every indexed document)")
    p.add_argument("--columns", default="battery", help="column set, see `lattice columns` (default: battery)")
    p.add_argument("--csv", type=Path, help="also write the cells to this CSV file")
    p.add_argument("--no-highlight", action="store_true",
                   help=f"don't save PDF copies with the quotes marked in {HIGHLIGHT_DIR}")

    p = commands.add_parser("eval", help="measure retrieval on a questions file (JSON lines)")
    p.add_argument("questions", type=Path)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--no-rerank", action="store_true", help="skip the slower rerank setting")

    p = commands.add_parser("web", help="open Lattice in the browser: ask, choose columns, fill the table")
    p.add_argument("--port", type=int, default=8321)
    p.add_argument("--no-browser", action="store_true", help="only print the address")


def run(args: argparse.Namespace, settings: Settings) -> None:
    try:
        {"index": run_index, "docs": run_docs, "retrieve": run_retrieve, "ask": run_ask,
         "columns": run_columns, "extract": run_extract, "eval": run_eval, "web": run_web}[args.command](args, settings)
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
        print(f"{n}. {title[:60]} | p.{page_label(h.chunk.pages)} {h.chunk.section or ''} | {ranks} | score {h.score:.3f}")
        print(f"   {h.chunk.text[:220]}...")
    print(f"\n{len(hits)} passages in {elapsed:.2f} s ({args.mode}{' + rerank' if args.rerank else ''})")


def _save_highlights(store, doc_id: str, out: Path, quotes: list) -> None:
    from lattice.trust.highlight import highlight_quotes

    try:
        missed = highlight_quotes(Path((store.document(doc_id) or {})["path"]), out, quotes)
    except Exception as error:                                # e.g. the PDF was moved: keep the answers
        print(f"  Could not save a highlighted copy: {error}")
    else:
        print(f"  Quotes marked in {out}" + (f" (not marked: {'; '.join(missed)})" if missed else ""))


def run_ask(args, settings: Settings) -> None:
    from lattice import rag
    from lattice.answer.answer import answer_question
    from lattice.answer.memory import AnswerMemory
    from lattice.llm.ollama import OllamaLLM

    shown = 0

    def show(answer, n: int = 0, total: int = 0) -> None:     # each answer as soon as it is checked
        nonlocal shown
        for q in answer.quotes[shown:]:
            shown += 1
            print(f"{shown}. {q.title[:70]}, page {q.check.page_label}\n   \"{q.check.printed}\"\n", flush=True)

    store, memory = rag.open_store(settings), AnswerMemory(settings.answers_path)
    key = memory.key(args.question, store, settings.llm_model, args.k)
    answer = memory.get(key)
    if answer:
        print("(Checked before, so shown right away.)\n")
    else:
        retriever = rag.make_retriever(settings, rerank=True)
        with OllamaLLM() as llm:
            answer = answer_question(args.question, retriever, retriever.store, llm, k=args.k, progress=show)
        memory.put(key, answer)
    show(answer)
    if not answer.passages:
        print("Nothing in the indexed papers is close to this question. Try the words a paper would use.")
        return
    if not answer.quotes:
        print("No sentence in the passages found answers this question.\n")
    if answer.quotes and not args.no_highlight:
        print("To read around a sentence, open the copy of its paper:")
        by_paper: dict[str, list] = {}
        for n, q in enumerate(answer.quotes, start=1):
            by_paper.setdefault(q.doc_id, []).append((f"Answer {n}: {args.question}", q.check.parts))
        for doc_id, quotes in by_paper.items():               # own name, so extract's copy isn't replaced
            _save_highlights(store, doc_id, HIGHLIGHT_DIR / f"ask-{doc_id}.pdf", quotes)
        print()
    print(f"Searched {answer.passages} relevant passage(s) from {answer.papers} paper(s); "
          f"{len({q.doc_id for q in answer.quotes})} had an answer.")
    if answer.off_topic:
        print(f"({answer.off_topic} left out: the check found they don't answer the question)")


def run_columns(args, settings: Settings) -> None:
    from lattice import rag
    from lattice.llm.ollama import OllamaLLM
    from lattice.matrix import columns as sets

    folder, name = settings.columns_dir, args.name or "my"
    changing = args.question or args.add or args.remove
    if not changing and not args.name:
        for known in sets.set_names(folder):
            print(f"{known}: {', '.join(c.name for c in sets.load_columns(folder, known))}")
        return

    wishes = [sets.parse_wish(w) for w in args.add]           # a typo fails before the slow AI call
    if args.question:                                         # a question starts the set afresh
        titles = [d["title"] for d in rag.open_store(settings).documents()]
        with OllamaLLM() as llm:
            columns = sets.suggest_columns(llm, args.question, titles)
    elif changing and name not in sets.set_names(folder):
        columns = []
    else:
        columns = sets.load_columns(folder, name)
    if changing:
        columns = sets.merge(sets.remove(columns, args.remove), wishes)
        sets.save_columns(folder, name, columns)

    print(f"Column set {name!r}:")
    for n, c in enumerate(columns, start=1):
        print(f"  {n}. {c.name}{f' [{c.unit}]' if c.unit else ''}: {c.description}")
    print(f"\nChange it:  lattice columns --name {name} --add \"Name [unit]: what to look for\" --remove \"Name\"")
    print(f"Use it:     lattice extract --columns {name}")


def run_extract(args, settings: Settings) -> None:
    from lattice import rag
    from lattice.llm.ollama import OllamaLLM
    from lattice.matrix.extract import extract_cell
    from lattice.matrix.columns import load_columns

    columns = load_columns(settings.columns_dir, args.columns)
    retriever = rag.make_retriever(settings, rerank=True)
    store = retriever.store
    doc_ids = [args.doc] if args.doc else [d["doc_id"] for d in store.documents()]

    rows, cells = [], 0
    with OllamaLLM() as llm:
        for doc_id in doc_ids:
            title = (store.document(doc_id) or {}).get("title", doc_id)
            quotes = []
            print(f"\n{title[:80]} ({doc_id})")
            for column in columns:
                cells += 1
                empty = {"doc_id": doc_id, "title": title, "column": column.name, "value": "", "unit": "",
                         "condition": "", "quote": "", "page": "", "status": "", "check": "", "cites_other_work": ""}
                try:
                    cell = extract_cell(llm, retriever, store, doc_id, column)
                except LatticeError as error:                 # one failed cell must not lose the others
                    print(f"  {column.name}: failed ({error})")
                    rows.append(empty | {"status": "failed", "check": str(error)})
                    continue
                if not cell.values:
                    why = "; ".join(dict.fromkeys(r.reason for r in cell.rejected))
                    print(f"  {column.name}: {'not reported' if not why else f'not confirmed ({why})'}")
                    rows.append(empty | {"status": cell.status, "check": why})
                    continue
                print(f"  {column.name}:")
                for value in cell.values:                     # one row per value
                    best = value.sources[0].check
                    note = " [cites other work]" if value.cites_other_work else ""
                    print(f"    {value.shown}{f' ({value.condition})' if value.condition else ''}, p. {value.pages}{note}")
                    print(f"        \"{best.printed}\"", flush=True)
                    rows.append(empty | {
                        "value": value.value, "unit": value.unit or "", "condition": value.condition or "",
                        "quote": best.printed, "page": f"p. {value.pages}", "status": cell.status,
                        "cites_other_work": "yes" if value.cites_other_work else ""})
                quotes += cell.marks()
            if quotes and not args.no_highlight:
                _save_highlights(store, doc_id, HIGHLIGHT_DIR / f"{doc_id}.pdf", quotes)
    if args.csv and rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: Excel keeps °C
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {cells} cells ({len(rows)} rows) to {args.csv}")


def run_web(args, settings: Settings) -> None:
    from lattice.web.server import serve

    serve(settings, args.port, browser=not args.no_browser)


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
