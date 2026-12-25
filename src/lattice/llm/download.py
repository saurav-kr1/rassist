"""Downloads a local model through Ollama, in the background, one at a time."""

import json
import logging
import threading

import httpx

from lattice.errors import LatticeError

logger = logging.getLogger(__name__)


class Download:
    def __init__(self, base_url: str, *, transport: httpx.BaseTransport | None = None) -> None:
        self._base_url, self._transport = base_url, transport
        self._lock, self._cancel = threading.Lock(), threading.Event()
        self._now = {"model": None, "state": "idle", "done": 0, "total": 0, "error": None}

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._now)

    def start(self, model: str) -> None:
        with self._lock:
            if self._now["state"] == "running":
                raise LatticeError(f"{self._now['model']} is still downloading. Wait for it, or cancel it.")
            self._cancel.clear()
            self._now = {"model": model, "state": "running", "done": 0, "total": 0, "error": None}
        threading.Thread(target=self._run, args=(model,), daemon=True).start()

    def cancel(self) -> None:
        self._cancel.set()

    def _run(self, model: str) -> None:
        state, error = "error", None
        try:
            state = self._pull(model)
        except LatticeError as problem:
            error = str(problem)
        except httpx.HTTPError:
            error = "The download stopped: Ollama can't be reached. Is it still running?"
        except Exception as problem:
            logger.exception("Downloading %s failed", model)
            error = f"The download failed: {problem}"
        with self._lock:
            self._now.update(state=state, error=error)

    def _pull(self, model: str) -> str:
        parts: dict[str, tuple[int, int]] = {}                # a model is several files: (done, total) of each
        finished = False
        # Checking a big file at the end can take minutes without any news.
        with (httpx.Client(base_url=self._base_url, timeout=httpx.Timeout(600.0, connect=5.0),
                           transport=self._transport) as http,
              http.stream("POST", "/api/pull", json={"model": model, "stream": True}) as reply):
            if reply.status_code != 200:
                raise LatticeError(f"Ollama could not start the download (HTTP {reply.status_code}).")
            for line in reply.iter_lines():
                if self._cancel.is_set():                     # Ollama keeps the part it has, and goes on from there next time
                    return "cancelled"
                if not line.strip():
                    continue
                news = json.loads(line)
                if news.get("error"):
                    raise LatticeError(f"The download failed: {news['error']}")
                finished = news.get("status") == "success"
                if news.get("digest") and news.get("total"):
                    parts[news["digest"]] = (news.get("completed", 0), news["total"])
                    with self._lock:
                        self._now.update(done=sum(d for d, _ in parts.values()), total=sum(t for _, t in parts.values()))
        if not finished:
            raise LatticeError("The download stopped before the end. Try again: it goes on from where it was.")
        return "done"
