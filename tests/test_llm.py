import json

import httpx
import pytest

from lattice.errors import LLMUnavailable
from lattice.llm.ollama import OllamaLLM


def make_llm(handler) -> OllamaLLM:
    return OllamaLLM(
        "http://ollama.test",
        "test-model",
        transport=httpx.MockTransport(handler),
    )


def test_generate_sends_messages_and_reads_reply():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": "  42 cycles  "},
            "prompt_eval_count": 30,
            "eval_count": 5,
        })

    with make_llm(handler) as llm:
        reply = llm.generate("How many?", system="Be brief.", temperature=0.0)

    assert seen["path"] == "/api/chat"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["stream"] is False
    assert seen["body"]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert seen["body"]["messages"][1] == {"role": "user", "content": "How many?"}
    assert reply.text == "42 cycles"
    assert reply.prompt_tokens == 30
    assert reply.output_tokens == 5


def test_missing_model_gives_clear_error():
    def handler(request):
        return httpx.Response(404, json={"error": "model not found"})

    with make_llm(handler) as llm, pytest.raises(LLMUnavailable, match="ollama pull"):
        llm.generate("hi")


def test_ollama_not_running_gives_clear_error():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    with make_llm(handler) as llm, pytest.raises(LLMUnavailable, match="running"):
        llm.generate("hi")


def test_slow_reply_is_not_reported_as_ollama_not_running():
    def handler(request):
        assert json.loads(request.content)["options"]["num_predict"] > 0
        raise httpx.ReadTimeout("slow")

    with make_llm(handler) as llm, pytest.raises(LLMUnavailable, match="too long"):
        llm.generate("hi", json_schema={})
