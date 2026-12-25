"""Runs the slow AI work for the web page: one job at a time, in one thread, with progress and a stop button."""

import json
import logging
import queue
import threading
import time
from pathlib import Path

from lattice import rag
from lattice.answer.answer import Answer, answer_question
from lattice.answer.memory import AnswerMemory
from lattice.cli_rag import HIGHLIGHT_DIR
from lattice.config import Settings
from lattice.errors import LatticeError
from lattice.llm.ollama import OllamaLLM
from lattice.matrix.columns import suggest_columns
from lattice.matrix.extract import Cell, extract_cell
from lattice.matrix.schema import Column
from lattice.trust.highlight import highlight_quotes

logger = logging.getLogger(__name__)

KINDS = ("ask", "suggest", "extract")


class Stopped(Exception):
    """The user pressed Stop. Not a LatticeError, so a table being filled doesn't carry on."""


class _WatchedLLM:
    """Passes calls on to the real LLM, and obeys Stop between them."""

    def __init__(self, llm, check_stop) -> None:
        self._llm, self._check_stop, self.model = llm, check_stop, llm.model

    def generate(self, prompt: str, **options):
        self._check_stop()
        reply = self._llm.generate(prompt, **options)
        self._check_stop()
        return reply


class Jobs:
    """`last` keeps the newest job of each kind and is saved to disk, so a filled table survives a restart."""

    def __init__(self, settings: Settings, *, llm=OllamaLLM, make_retriever=rag.make_retriever,
                 marked_dir: Path = HIGHLIGHT_DIR, saved: Path | None = None) -> None:
        self.settings, self._llm, self._make_retriever = settings, llm, make_retriever
        self.marked_dir, self._saved = marked_dir, saved
        self._lock, self._stop, self._queue = threading.RLock(), threading.Event(), queue.Queue()
        self._retriever, self._index_version = None, None
        self.last: dict[str, dict] = self._load()
        threading.Thread(target=self._work, daemon=True).start()

    # ---------- called by the web server ----------

    def start(self, kind: str, **request) -> None:
        with self._lock:
            if any(job["state"] == "running" for job in self.last.values()):
                raise LatticeError("The AI is still busy with the last request. Wait for it, or press Stop.")
            self._stop.clear()
            self.last[kind] = job = {
                "id": f"{kind}-{time.time_ns()}", "kind": kind, "state": "running", "message": "Starting",
                "done": 0, "total": 0, "started": time.time(), "seconds": 0, "error": None, "result": None,
                "question": request.get("question", "")}
        self._queue.put((job, request))

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self) -> dict:
        with self._lock:
            for job in self.last.values():
                if job["state"] == "running":
                    job["seconds"] = time.time() - job["started"]
                    job["stopping"] = self._stop.is_set()
            return json.loads(json.dumps(self.last))

    # ---------- the worker thread ----------

    def _work(self) -> None:                                  # SQLite wants one thread, and so does the CPU
        while True:
            job, request = self._queue.get()
            state, error = "done", None
            try:
                getattr(self, f"_{job['kind']}")(job, **request)
            except Stopped:
                state = "stopped"
            except LatticeError as problem:
                state, error = "error", str(problem)
            except Exception as problem:
                logger.exception("%s failed", job["kind"])
                state, error = "error", f"Something went wrong: {problem}"
            self._set(job, state=state, error=error, seconds=time.time() - job["started"], stopping=False)
            self._save()

    def _set(self, job: dict, **changes) -> None:
        with self._lock:
            job.update(changes)

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise Stopped

    def _open(self, job: dict):
        """The search engine, kept between jobs and reloaded when `lattice index` has changed the index."""
        db = self.settings.index_dir / "lattice.db"
        version = db.stat().st_mtime_ns if db.is_file() else None
        if self._retriever is None or version != self._index_version:
            self._set(job, message="Loading the search models")
            self._retriever = self._make_retriever(self.settings, rerank=True)
            self._index_version = db.stat().st_mtime_ns if db.is_file() else None
        return self._retriever

    def _ask(self, job: dict, question: str) -> None:
        store, memory = rag.open_store(self.settings), AnswerMemory(self.settings.answers_path)
        try:
            key = memory.key(question, store, self.settings.llm_model)
            quotes: list[dict] = []

            def show(answer: Answer) -> None:                 # only ever holds checked answers
                for q in answer.quotes[len(quotes):]:
                    own = [(f"Answer {n}: {question}", o.check.parts)
                           for n, o in enumerate(answer.quotes, start=1) if o.doc_id == q.doc_id]
                    pdf = self._mark(store, q.doc_id, f"ask-{q.doc_id}.pdf", own)
                    quotes.append({"title": q.title, "text": q.check.printed, "pages": q.check.page_label,
                                   "page": q.check.parts[0].page_no, "pdf": pdf})
                self._set(job, result=answer.model_dump(exclude={"quotes"}) | {"quotes": list(quotes)})

            def progress(answer: Answer, n: int, total: int) -> None:
                show(answer)
                self._set(job, message=f"Checking likely answer {n} of {total}", done=n - 1, total=total)

            answer = memory.get(key)
            if answer is None:
                retriever = self._open(job)
                self._set(job, message="Searching the papers")
                with self._llm() as llm:
                    watched = _WatchedLLM(llm, self._check_stop)
                    answer = answer_question(question, retriever, retriever.store, watched, progress=progress)
                memory.put(key, answer)
            show(answer)
        finally:
            store.close()

    def _suggest(self, job: dict, question: str) -> None:
        self._set(job, message="Thinking of columns")
        store = rag.open_store(self.settings)
        titles = [d["title"] for d in store.documents()]
        store.close()
        with self._llm() as llm:
            columns = suggest_columns(_WatchedLLM(llm, self._check_stop), question, titles)
        self._set(job, result=[c.model_dump() for c in columns])

    def _extract(self, job: dict, columns: list[Column], doc_ids: list[str]) -> None:
        papers: list[dict] = []
        self._set(job, total=len(columns) * len(doc_ids),
                  result={"columns": [c.name for c in columns], "papers": papers})
        retriever = self._open(job)
        store = retriever.store
        with self._llm() as real:
            llm = _WatchedLLM(real, self._check_stop)
            for doc_id in doc_ids:
                title = (store.document(doc_id) or {}).get("title", doc_id)
                paper = {"title": title, "pdf": None, "finished": False, "cells": []}
                with self._lock:
                    papers.append(paper)
                quotes = []
                try:
                    for column in columns:
                        self._check_stop()
                        self._set(job, message=f"Looking for “{column.name}” in “{title}”")
                        try:
                            cell = extract_cell(llm, retriever, store, doc_id, column)
                        except LatticeError as error:         # one failed cell must not lose the others
                            shown = {"status": "failed", "reason": str(error), "values": []}
                        else:
                            shown = _show(cell)
                            quotes += cell.marks()
                        with self._lock:
                            paper["cells"].append(shown)
                            job["done"] += 1
                finally:                                      # also when stopped: keep what was found
                    pdf = self._mark(store, doc_id, f"{doc_id}.pdf", quotes) if quotes else None
                    with self._lock:
                        paper.update(pdf=pdf, finished=True)
                    self._save()

    def _mark(self, store, doc_id: str, name: str, quotes: list) -> str | None:
        """Save the highlighted copy; its file name, or None if that failed (e.g. the PDF was moved)."""
        try:
            highlight_quotes(Path(store.document(doc_id)["path"]), self.marked_dir / name, quotes)
        except Exception as error:
            logger.warning("Could not save a highlighted copy of %s: %s", doc_id, error)
            return None
        return name

    # ---------- keeping results ----------

    def _save(self) -> None:
        if self._saved:
            try:
                self._saved.parent.mkdir(parents=True, exist_ok=True)
                self._saved.write_text(json.dumps(self.snapshot()), encoding="utf-8")
            except OSError as error:
                logger.warning("Could not save the results: %s", error)

    def _load(self) -> dict:
        try:
            last = json.loads(self._saved.read_text(encoding="utf-8")) if self._saved else {}
            for paper in (last.get("extract", {}).get("result") or {}).get("papers", []):
                paper["cells"] = [_one_value_cell(c) for c in paper["cells"]]
        except (OSError, ValueError, KeyError):               # none yet, or damaged: start empty
            return {}
        for job in last.values():
            if job["state"] == "running":                     # the program was closed half way
                job["state"] = "stopped"
        return last


def _show(cell: Cell) -> dict:
    """What the page needs of a cell."""
    return {"status": cell.status,
            "reason": "; ".join(dict.fromkeys(f"“{r.value}”: {r.reason}" for r in cell.rejected)) if not cell.values else "",
            "values": [{"value": v.shown, "condition": v.condition or "", "pages": v.pages, "cites": v.cites_other_work,
                        "sources": [{"quote": s.check.printed, "pages": s.check.page_label,
                                     "page": s.check.parts[0].page_no, "condition": s.condition or "",
                                     "cites": s.cites_other_work} for s in v.sources]}
                       for v in cell.values]}


def _one_value_cell(old: dict) -> dict:
    """A cell saved before cells could hold several values."""
    if "values" in old or old["status"] == "failed":
        return old | {"values": old.get("values", [])}
    source = {"quote": old["quote"], "pages": old["pages"], "condition": old["condition"] or "", "cites": False,
              "page": old["parts"][0]["page"] if old["parts"] else 0}
    value = {"value": old["value"], "condition": source["condition"], "pages": old["pages"], "cites": False,
             "sources": [source]}
    return {"status": old["status"], "reason": old["reason"],
            "values": [value] if old["status"] == "quote_verified" else []}
