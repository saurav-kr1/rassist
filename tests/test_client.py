import httpx
import pytest

from lattice.errors import PermanentHTTPError, TransientHTTPError
from lattice.net.cache import ResponseCache, make_key
from lattice.net.client import BaseClient, parse_retry_after


def no_wait(retry_state) -> float:
    """Retry immediately so the tests run fast."""
    return 0


def make_client(handler, cache=None, max_attempts=3) -> BaseClient:
    """A client whose requests go to `handler` instead of the internet."""
    return BaseClient(
        "https://api.example.org",
        cache=cache,
        max_attempts=max_attempts,
        wait=no_wait,
        transport=httpx.MockTransport(handler),
    )


def test_success_returns_json():
    def handler(request):
        return httpx.Response(200, json={"ok": True})

    with make_client(handler) as client:
        assert client.get_json("/works") == {"ok": True}


def test_retries_transient_error_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"ok": True})

    with make_client(handler) as client:
        assert client.get_json("/works") == {"ok": True}
    assert len(calls) == 3


def test_permanent_error_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404)

    with make_client(handler) as client, pytest.raises(PermanentHTTPError) as info:
        client.get_json("/works")
    assert info.value.status == 404
    assert len(calls) == 1


def test_gives_up_after_max_attempts():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, headers={"Retry-After": "0"})

    with make_client(handler, max_attempts=2) as client, pytest.raises(TransientHTTPError):
        client.get_json("/works")
    assert len(calls) == 2


def test_cache_hit_skips_network_and_errors_are_not_cached(tmp_path):
    cache = ResponseCache(tmp_path / "cache.sqlite")
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"n": len(calls)})

    with make_client(handler, cache=cache) as client:
        first = client.get_json("/works", {"search": "x"})
        second = client.get_json("/works", {"search": "x"})
        fresh = client.get_json("/works", {"search": "x"}, use_cache=False)
    assert first == second == {"n": 1}
    assert fresh == {"n": 2}
    assert len(calls) == 2

    def failing(request):
        return httpx.Response(500)

    with make_client(failing, cache=cache, max_attempts=1) as client:
        with pytest.raises(TransientHTTPError):
            client.get_json("/other")
    assert cache.get(make_key("https://api.example.org", "/other", None), 3600) is None
    cache.close()


def test_make_key_ignores_param_order():
    a = make_key("https://x", "/w", {"a": 1, "b": 2})
    b = make_key("https://x", "/w", {"b": 2, "a": 1})
    assert a == b


@pytest.mark.parametrize(
    ("headers", "expected"),
    [({"Retry-After": "5"}, 5.0), ({}, None), ({"Retry-After": "soon"}, None)],
)
def test_parse_retry_after(headers, expected):
    assert parse_retry_after(httpx.Response(429, headers=headers)) == expected


def test_cache_clear_removes_everything(tmp_path):
    cache = ResponseCache(tmp_path / "cache.sqlite")
    cache.set("k1", {"a": 1})
    cache.set("k2", {"b": 2})
    assert cache.clear() == 2
    assert cache.get("k1", 3600) is None
    cache.close()
