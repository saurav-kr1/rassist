import json
import threading
import time

import httpx
import pytest

from lattice.errors import LatticeError
from lattice.llm.download import Download


def run(lines, status=200):
    def handler(request):
        assert request.url.path == "/api/pull" and json.loads(request.content)["model"] == "m"
        return httpx.Response(status, content="\n".join(json.dumps(line) for line in lines))

    download = Download("http://ollama.test", transport=httpx.MockTransport(handler))
    download.start("m")
    return finished(download)


def finished(download):
    for _ in range(500):
        if (now := download.snapshot())["state"] != "running":
            return now
        time.sleep(0.01)
    raise AssertionError("still running")


def test_progress_adds_up_all_the_files():
    now = run([{"status": "pulling manifest"}, {"status": "pulling a", "digest": "a", "total": 100},
               {"status": "pulling a", "digest": "a", "total": 100, "completed": 100},
               {"status": "pulling b", "digest": "b", "total": 10, "completed": 10}, {"status": "success"}])
    assert now == {"model": "m", "state": "done", "done": 110, "total": 110, "error": None}


def test_failures_are_clear():
    assert "no space left" in run([{"error": "no space left on device"}])["error"]
    assert "before the end" in run([{"status": "pulling manifest"}])["error"]      # never called done by mistake
    assert "HTTP 500" in run([], status=500)["error"]


def test_cancel_and_one_at_a_time():
    more = threading.Event()

    class Slow(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"status": "pulling a", "digest": "a", "total": 100, "completed": 5}\n'
            more.wait(5)
            yield b'{"status": "success"}\n'

    download = Download("http://ollama.test", transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Slow())))
    download.start("m")
    with pytest.raises(LatticeError, match="still downloading"):
        download.start("other")
    download.cancel()
    more.set()
    assert finished(download)["state"] == "cancelled"
