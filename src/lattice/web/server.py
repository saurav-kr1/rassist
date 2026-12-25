"""A small web server for the page, on this computer only. Needs nothing beyond Python itself."""

import json
import logging
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from lattice import rag
from lattice.config import Settings
from lattice.errors import LatticeError
from lattice.llm import choices
from lattice.llm.download import Download
from lattice.matrix import columns as sets
from lattice.matrix.arrange import arrange
from lattice.matrix.count import count_papers
from lattice.matrix.schema import COLUMN_SETS, Column
from lattice.web.jobs import Jobs

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("page.html")
SAVED = Path("data/out/web.json")
MAX_BODY = 1_000_000
COLUMNS = TypeAdapter(list[Column])


class Api:
    """What the page can ask for. Each method takes the request's JSON and returns JSON."""

    def __init__(self, settings: Settings, jobs: Jobs) -> None:
        self.settings, self.jobs = settings, jobs
        self.downloads = Download(settings.llm_base_url)

    def _papers(self) -> list[dict]:
        store = rag.open_store(self.settings)                 # SQLite connections can't be shared by threads
        try:
            return [{k: d[k] for k in ("doc_id", "title", "year", "n_pages")} for d in store.documents()]
        finally:
            store.close()

    def _sets(self) -> list[dict]:
        found, folder = [], self.settings.columns_dir
        for name in sets.set_names(folder):
            try:
                columns = sets.load_columns(folder, name)
            except LatticeError as error:                     # one broken file must not break the page
                logger.warning("%s", error)
                continue
            found.append({"name": name, "columns": [c.model_dump() for c in columns]})
        return found

    def state(self) -> dict:
        return {"papers": self._papers(), "sets": self._sets(), "builtin": list(COLUMN_SETS),
                **self._ai()}

    def _ai(self) -> dict:
        return {"model": self.jobs.model, "ais": choices.describe(self.settings),
                "problem": choices.problem(self.settings, self.jobs.model), "download": self.downloads.snapshot()}

    def ai(self, body: dict) -> dict:
        """Without a model: only look again at what is ready. An online AI needs the user's clear yes."""
        if "model" in body:
            choice = choices.find(self.settings, str(body["model"]))
            if not choice:
                raise LatticeError("Lattice does not know this AI.")
            if choice.online and body.get("agreed") is not True:
                raise LatticeError(f"First agree that parts of your papers are sent to {choice.name}.")
            self.jobs.use(choice.model)
        return self._ai()

    def download(self, body: dict) -> dict:
        """Only models from the list, so the page can't make Ollama fetch anything else."""
        choice = choices.find(self.settings, str(body.get("model")))
        if not choice or choice.online:
            raise LatticeError("Lattice can't download this AI.")
        self.downloads.start(choice.model)
        return self.downloads.snapshot()

    def cancel(self, body: dict) -> dict:
        self.downloads.cancel()
        return self.downloads.snapshot()

    def ask(self, body: dict) -> dict:
        return self._start("ask", question=_question(body))

    def suggest(self, body: dict) -> dict:
        return self._start("suggest", question=_question(body))

    def extract(self, body: dict) -> dict:
        columns, known = _columns(body), {p["doc_id"] for p in self._papers()}
        doc_ids = [d for d in body.get("doc_ids") or [] if d in known]
        if not doc_ids:
            raise LatticeError("Choose at least one paper.")
        return self._start("extract", columns=columns, doc_ids=doc_ids)

    def save(self, body: dict) -> dict:
        sets.save_columns(self.settings.columns_dir, str(body.get("name", "")).strip(), _columns(body))
        return {"sets": self._sets()}

    def names(self, body: dict) -> dict:
        return self._start("names", column=_columns({"columns": [body.get("column")]})[0])

    def group(self, body: dict) -> dict:
        if not (self.jobs.last.get("extract") or {}).get("result"):
            raise LatticeError("Fill the table first.")
        return self._start("group", columns=_columns(body))

    def choose(self, body: dict) -> dict:
        try:
            place = [int(body[k]) for k in ("paper", "column", "value")]
            group = None if body["group"] is None else str(body["group"])
            by = None if body.get("by") is None else int(body["by"])
        except (KeyError, TypeError, ValueError) as error:
            raise LatticeError("This group can't be read.") from error
        self.jobs.set_group(str(body.get("table")), *place, group, by)
        return self.jobs.snapshot()

    def count(self, body: dict) -> dict:
        table = (self.jobs.snapshot().get("extract") or {}).get("result")
        rows, across = body.get("rows"), body.get("across")
        if not table or type(rows) is not int or type(across) not in (int, type(None)):
            raise LatticeError("Fill the table and choose a column first.")
        return count_papers(table, rows, across)

    def arrange(self, body: dict) -> dict:
        table = (self.jobs.snapshot().get("extract") or {}).get("result")
        if not table or type(body.get("by")) is not int:
            raise LatticeError("Fill the table and choose a column first.")
        return {"places": arrange(table, body["by"])}

    def stop(self, body: dict) -> dict:
        self.jobs.stop()
        return self.jobs.snapshot()

    def _start(self, kind: str, **request) -> dict:
        self.jobs.start(kind, **request)
        return self.jobs.snapshot()


def _question(body: dict) -> str:
    question = " ".join(str(body.get("question", "")).split())
    if not question:
        raise LatticeError("Type a question first.")
    return question


def _columns(body: dict) -> list[Column]:
    try:
        columns = COLUMNS.validate_python(body.get("columns"))
    except ValidationError as error:
        raise LatticeError("These columns can't be read.") from error
    columns = sets.merge([], [c for c in columns if c.name.strip()])
    if not columns:
        raise LatticeError("Choose at least one column.")
    return columns


def make_server(api: Api, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")     # a marked PDF changes under the same name
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: dict, status: int = 200) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def _from_here(self) -> bool:
            """Refuse other websites open in the same browser that try to reach this server."""
            here = self.server.server_address[1]
            if self.headers.get("Host") in (f"localhost:{here}", f"127.0.0.1:{here}"):
                return True
            self._json({"error": "Open the page at the address shown in the terminal."}, 403)
            return False

        def do_GET(self) -> None:
            if not self._from_here():
                return
            path = self.path.split("?")[0]
            pdf = re.fullmatch(r"/pdf/([A-Za-z0-9_-]+\.pdf)", path)
            if path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._answer(api.state)
            elif path == "/api/download":
                self._answer(api.downloads.snapshot)
            elif path == "/api/jobs":
                self._answer(api.jobs.snapshot)
            elif pdf and (file := api.jobs.marked_dir / pdf[1]).is_file():
                self._send(200, file.read_bytes(), "application/pdf")
            else:
                self._json({"error": "Not found"}, 404)

        def do_POST(self) -> None:
            if not self._from_here():
                return
            # Another site can't send this type without the browser asking us first, and we never agree.
            if self.headers.get("Content-Type") != "application/json":
                return self._json({"error": "Expected JSON"}, 415)
            actions = {f"/api/{a.__name__}": a for a in (
                api.ask, api.suggest, api.names, api.extract, api.group, api.choose, api.count, api.arrange,
                api.save, api.stop, api.ai, api.download, api.cancel)}
            try:
                size = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(size)) if 0 < size <= MAX_BODY else {}
            except ValueError:
                body = None
            if self.path not in actions or not isinstance(body, dict):
                return self._json({"error": "Bad request"}, 400)
            self._answer(lambda: actions[self.path](body))

        def _answer(self, action) -> None:
            try:
                data, status = action(), 200
            except LatticeError as error:
                data, status = {"error": str(error)}, 400
            except Exception as error:
                logger.exception("%s failed", self.path)
                data, status = {"error": f"Something went wrong: {error}"}, 500
            self._json(data, status)

        def log_message(self, format, *args) -> None:         # the page asks for news every second
            logger.debug(format, *args)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(settings: Settings, port: int, *, browser: bool = True) -> None:
    try:
        server = make_server(Api(settings, Jobs(settings, saved=SAVED)), port)
    except OSError as error:
        raise LatticeError(f"Can't use port {port} ({error.strerror}). Is Lattice already open? "
                           f"Otherwise try: lattice web --port {port + 1}") from error
    address = f"http://localhost:{port}"
    print(f"Lattice is open at {address}\nKeep this terminal open. Press Ctrl+C here to close Lattice.")
    if browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed.")
    finally:
        server.server_close()
