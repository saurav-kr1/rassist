import json
import threading
import time

import httpx
import pytest
from rag_helpers import FakeEmbedder, FakeLLM, make_pdf
from test_answer import Ranker

from lattice.config import Settings
from lattice.ingest.indexer import index_documents
from lattice.ingest.sources import FolderSource
from lattice.retrieve.hybrid import Retriever
from lattice.store.db import Store
from lattice.store.vectors import MemoryVectorStore
from lattice.web.jobs import Jobs
from lattice.web.server import Api, make_server

SENTENCE = "The maximum temperature of the cells reached 48 °C at 2C."
REPLIES = {
    "Verdict": {"sentence_says": "x", "answers": True},
    "Suggestion": {"columns": [{"name": "Peak", "description": "peak temperature", "unit": "°C"}]},
    "ListedValues": {"values": [{"value": "48", "unit": "°C", "condition": "at 2C"}]},
}


class LLM(FakeLLM):
    """Answers by the kind of JSON asked for. `gate` can hold a reply back."""

    gate = threading.Event()

    def __enter__(self): return self
    def __exit__(self, *_): pass

    def generate(self, prompt, **options):
        assert self.gate.wait(5)
        reply = REPLIES.get(options["json_schema"]["title"], {"value_is": "a temperature", "fits": True})
        self.replies = [json.dumps(reply)]
        return super().generate(prompt, **options)


@pytest.fixture
def web(tmp_path):
    LLM.gate.set()
    settings = Settings(_env_file=None, index_dir=tmp_path / "index", columns_dir=tmp_path / "columns",
                        answers_path=tmp_path / "answers.json",
                        llm_base_url="http://127.0.0.1:9")
    make_pdf(tmp_path / "pdf" / "a.pdf", [{"left": f"The module was tested. {SENTENCE} Then it cooled."}])
    vectors, emb = MemoryVectorStore(), FakeEmbedder()

    def retriever(settings, rerank):
        return Retriever(Store(settings.index_dir / "lattice.db"), emb, vectors, Ranker())

    store = Store(settings.index_dir / "lattice.db")
    index_documents(FolderSource(tmp_path / "pdf").documents(), store, vectors, emb, source="folder")

    jobs = Jobs(settings, llm=LLM, make_retriever=retriever, marked_dir=tmp_path / "marked", saved=tmp_path / "web.json")
    server = make_server(Api(settings, jobs), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with httpx.Client(base_url=f"http://127.0.0.1:{server.server_address[1]}") as client:
        client.jobs, client.saved, client.settings = jobs, tmp_path / "web.json", settings
        yield client
    LLM.gate.set()
    server.shutdown()
    server.server_close()


def finish(web, kind):
    for _ in range(500):
        job = web.get("/api/jobs").json()[kind]
        if job["state"] != "running":
            return job
        time.sleep(0.01)
    raise AssertionError("still running")


def test_page_and_state(web):
    assert "<title>Lattice</title>" in web.get("/").text
    state = web.get("/api/state").json()
    assert [p["title"] for p in state["papers"]] == ["a"]
    assert [s["name"] for s in state["sets"]] == ["battery"]
    assert "not running" in state["problem"]


def test_choosing_the_ai(web):
    state = web.get("/api/state").json()
    assert state["model"] == "qwen2.5:3b" and [a["name"] for a in state["ais"]] == [
        "Light", "Balanced", "Large", "Claude", "OpenAI"]
    claude = state["ais"][3]
    assert claude["online"] and "ANTHROPIC_API_KEY" in claude["missing"]

    assert web.post("/api/ai", json={"model": "nope"}).status_code == 400
    refused = web.post("/api/ai", json={"model": claude["model"]})       # online only after a clear yes
    assert refused.status_code == 400 and "agree" in refused.json()["error"]
    assert web.jobs.model == "qwen2.5:3b"

    assert web.post("/api/ai", json={"model": claude["model"], "agreed": True}).json()["model"] == claude["model"]
    assert Jobs(web.settings, saved=web.saved).model == claude["model"]   # remembered after a restart

    LLM.gate.clear()
    web.post("/api/suggest", json={"question": "how hot?"})
    assert web.post("/api/ai", json={"model": "qwen2.5:7b"}).status_code == 400     # not in the middle of a job
    LLM.gate.set()
    assert finish(web, "suggest")["model"] == claude["model"]


def test_only_listed_local_models_can_be_downloaded(web):
    claude = web.get("/api/state").json()["ais"][3]["model"]
    for model in ("anything", claude):
        assert web.post("/api/download", json={"model": model}).status_code == 400
    assert web.get("/api/download").json()["state"] == "idle"
    web.post("/api/download", json={"model": "qwen2.5:7b"})               # Ollama is not running in tests
    for _ in range(500):
        if (now := web.get("/api/download").json())["state"] != "running":
            break
        time.sleep(0.01)
    assert now["state"] == "error" and "Ollama" in now["error"]


def test_ask_gives_the_sentence_and_a_marked_pdf(web):
    assert web.post("/api/ask", json={"question": " "}).json() == {"error": "Type a question first."}
    web.post("/api/ask", json={"question": "maximum temperature"})
    job = finish(web, "ask")
    assert job["error"] is None
    [quote] = job["result"]["quotes"]
    assert (quote["text"], quote["pages"]) == (SENTENCE, "1")
    pdf = web.get(f"/pdf/{quote['pdf']}")
    assert pdf.headers["content-type"] == "application/pdf" and pdf.content.startswith(b"%PDF")

    LLM.gate.clear()                                              # the same question again needs no AI
    web.post("/api/ask", json={"question": "Maximum temperature?"})
    again = finish(web, "ask")
    assert again["state"] == "done" and again["result"]["quotes"] == job["result"]["quotes"]


def test_suggest_save_and_fill_the_table(web):
    web.post("/api/suggest", json={"question": "how hot?"})
    columns = finish(web, "suggest")["result"]
    assert columns[0]["name"] == "Peak"

    saved = web.post("/api/save", json={"name": "heat", "columns": columns}).json()
    assert [s["name"] for s in saved["sets"]] == ["battery", "heat"]
    assert web.post("/api/save", json={"name": "../x", "columns": columns}).status_code == 400

    doc_ids = [p["doc_id"] for p in web.get("/api/state").json()["papers"]]
    assert web.post("/api/extract", json={"columns": columns, "doc_ids": ["nope"]}).status_code == 400
    web.post("/api/extract", json={"columns": columns, "doc_ids": doc_ids})
    job = finish(web, "extract")
    [paper] = job["result"]["papers"]
    assert (job["done"], job["total"], paper["finished"]) == (1, 1, True)
    [value] = paper["cells"][0]["values"]
    assert (value["value"], value["condition"], value["pages"]) == ("48 °C", "at 2C", "1")
    assert SENTENCE in value["sources"][0]["quote"]
    assert value["amount"] == {"shown": "= 48 °C", "text": "48", "unit": "°C", "same": True}
    assert web.get(f"/pdf/{paper['pdf']}").status_code == 200

    again = Jobs(web.settings, saved=web.saved)                   # the table is still there after a restart
    assert again.last["extract"]["result"] == job["result"]

    saved = json.loads(web.saved.read_text())                     # a table from before units were converted
    result = saved["extract"]["result"]
    result["columns"][0]["unit"] = "K"
    del result["papers"][0]["cells"][0]["values"][0]["amount"]
    web.saved.write_text(json.dumps(saved))
    [value] = Jobs(web.settings, saved=web.saved).last["extract"]["result"]["papers"][0]["cells"][0]["values"]
    assert value["amount"]["shown"] == "= 321.15 K"


def test_a_table_saved_before_several_values_still_opens(web):
    old = {"status": "quote_verified", "value": "TEC", "condition": None, "reason": "", "pages": "1", "quote": "TEC works.",
           "parts": [{"page": 1, "text": "TEC works."}]}
    missing = {"status": "not_reported", "value": "not reported", "condition": None, "reason": "", "pages": "", "quote": "", "parts": []}
    failed = {"status": "failed", "reason": "too slow"}
    web.saved.write_text(json.dumps({"extract": {"state": "done", "result": {
        "columns": ["Cooling", "B", "C"], "papers": [{"cells": [old, missing, failed]}]}}}))
    table = Jobs(web.settings, saved=web.saved).last["extract"]["result"]
    cells = table["papers"][0]["cells"]
    assert (table["columns"][0]["name"], table["columns"][0]["groups"], cells[0]["values"][0]["group"]) == ("Cooling", [], None)
    assert [[v["value"] for v in c["values"]] for c in cells] == [["TEC"], [], []]


def test_values_are_sorted_into_groups_and_the_user_can_change_them(web):
    column = {"name": "Limit", "description": "temperature limit", "kind": "text", "groups": ["48 °C", "Hot"]}
    doc_ids = [p["doc_id"] for p in web.get("/api/state").json()["papers"]]
    assert web.post("/api/group", json={"columns": [column]}).json() == {"error": "Fill the table first."}
    web.post("/api/extract", json={"columns": [column], "doc_ids": doc_ids})
    table = finish(web, "extract")

    def value():
        return web.get("/api/jobs").json()["extract"]["result"]["papers"][0]["cells"][0]["values"][0]

    assert (value()["value"], value()["group"], value()["group_by"]) == ("48 °C", "48 °C", "code")
    counted = web.post("/api/count", json={"rows": 0}).json()
    assert [len(row[0]["counted"]) for row in counted["cells"]] == [1, 0]
    assert web.post("/api/count", json={"rows": "0"}).status_code == 400
    assert web.post("/api/arrange", json={"by": 0}).json() == {"places": {}}      # its own values need no place
    assert web.post("/api/arrange", json={"by": "0"}).status_code == 400

    def sort(*groups):
        web.post("/api/group", json={"columns": [column | {"groups": groups}]})
        assert finish(web, "group")["state"] == "done"
        return value()["group"], value()["group_by"]

    REPLIES["GroupPick"] = {"value_is": "x", "group": "Warm"}
    assert sort("Hot", "Warm") == ("Warm", "ai")
    place = {"table": table["id"], "paper": 0, "column": 0, "value": 0}
    assert web.post("/api/choose", json=place | {"group": "Hot"}).status_code == 200
    assert web.post("/api/choose", json=place | {"group": "Icy"}).status_code == 400
    assert web.post("/api/choose", json=place | {"group": "Hot", "table": "old"}).status_code == 400
    assert sort("Hot", "Warm", "Cold") == ("Hot", "you")          # the user's choice stays
    assert sort("Warm") == ("Warm", "ai")                         # until its group is gone
    assert sort() == (None, None)
    assert value()["value"] == "48 °C"

    REPLIES["Names"] = {"groups": ["Warm", "Other"]}
    web.post("/api/names", json={"column": column})
    assert finish(web, "names")["result"] == {"column": "Limit", "groups": ["48 °C", "Hot", "Warm"]}


def test_one_job_at_a_time_and_stop(web):
    LLM.gate.clear()
    columns = [{"name": n, "description": "temperature", "kind": "text"} for n in ("One", "Two")]
    doc_ids = [p["doc_id"] for p in web.get("/api/state").json()["papers"]]
    web.post("/api/extract", json={"columns": columns, "doc_ids": doc_ids})
    assert "still busy" in web.post("/api/ask", json={"question": "x"}).json()["error"]
    web.post("/api/stop", json={})
    LLM.gate.set()
    job = finish(web, "extract")
    assert (job["state"], job["done"]) == ("stopped", 0)
    web.post("/api/ask", json={"question": "maximum temperature"})   # and it works again
    assert finish(web, "ask")["state"] == "done"


def test_other_websites_are_refused(web):
    assert web.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    assert web.post("/api/ask", content='{"question": "x"}', headers={"Content-Type": "text/plain"}).status_code == 415
    assert web.get("/pdf/..%2Fweb.json").status_code == 404


def test_the_user_can_say_which_group_a_number_belongs_to(web):
    columns = [{"name": "Rate", "description": "rate", "kind": "text", "groups": ["Fast", "Slow"]},
               {"name": "Peak", "description": "highest temperature", "kind": "quantity", "unit": "°C"}]
    web.post("/api/extract", json={"columns": columns, "doc_ids": [p["doc_id"] for p in web.get("/api/state").json()["papers"]]})
    table = finish(web, "extract")

    def place():
        return web.post("/api/arrange", json={"by": 0}).json()["places"]["0-1-0"]

    assert place()["group"] is None
    choice = {"table": table["id"], "paper": 0, "column": 1, "value": 0, "by": 0, "group": "Fast"}
    assert web.post("/api/choose", json=choice | {"group": "Other"}).status_code == 400
    after = web.post("/api/choose", json=choice).json()
    assert (place()["group"], place()["how"]) == ("Fast", "you")
    value = after["extract"]["result"]["papers"][0]["cells"][1]["values"][0]
    assert (value["group"], value["value"]) == (None, "48 °C")    # only where it belongs has changed
    assert Jobs(web.settings, saved=web.saved).last["extract"]["result"] == after["extract"]["result"]
