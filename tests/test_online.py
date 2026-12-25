import json

import httpx
import pytest
from pydantic import SecretStr

from lattice.config import Settings
from lattice.errors import LLMUnavailable
from lattice.llm import choices, online
from lattice.llm.ollama import OllamaLLM
from lattice.llm.online import ClaudeLLM, OpenAILLM, strict_schema
from lattice.matrix.columns import Suggestion
from lattice.matrix.extract import ListedValues

KEY = SecretStr("secret-key")
CLAUDE = {"stop_reason": "end_turn", "usage": {"input_tokens": 9, "output_tokens": 4},
          "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": '{"a": 1}'}]}
OPENAI = {"status": "completed", "usage": {"input_tokens": 9, "output_tokens": 4}, "output": [
    {"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": '{"a": 1}'}]}]}


def make(cls, *replies):
    """An AI that gets these (status, JSON) replies, and the list of requests it made."""
    seen, left = [], list(replies)

    def handler(request):
        seen.append(request)
        status, body = left.pop(0)
        return httpx.Response(status, json=body)

    return cls(KEY, "m", transport=httpx.MockTransport(handler)), seen


@pytest.mark.parametrize(("cls", "reply"), [(ClaudeLLM, CLAUDE), (OpenAILLM, OPENAI)])
def test_request_and_reply(cls, reply):
    llm, seen = make(cls, (200, reply))
    answer = llm.generate("Q", system="S", temperature=0.0, json_schema=ListedValues.model_json_schema())
    assert (answer.text, answer.prompt_tokens, answer.output_tokens) == ('{"a": 1}', 9, 4)
    body = json.loads(seen[0].content)
    assert seen[0].headers["Authorization"] == "Bearer secret-key" and "temperature" not in body
    if cls is ClaudeLLM:
        assert seen[0].url == "https://api.anthropic.com/v1/messages" and body["system"] == "S"
        assert body["output_config"]["format"]["schema"]["additionalProperties"] is False
    else:
        assert seen[0].url == "https://api.openai.com/v1/responses" and body["store"] is False
        assert body["instructions"] == "S" and body["text"]["format"]["strict"] is True


def test_schema_has_only_what_both_services_accept():
    listed = strict_schema(ListedValues.model_json_schema())
    values = listed["properties"]["values"]
    assert "maxItems" not in values and "At most" in values["description"]
    item = strict_schema(Suggestion.model_json_schema())["$defs"]["SuggestedColumn"]
    assert item["required"] == ["name", "description", "unit"] and item["additionalProperties"] is False
    assert "default" not in item["properties"]["unit"]
    named = strict_schema({"type": "object", "properties": {"title": {"type": "string", "title": "Title"}}})
    assert named["properties"] == {"title": {"type": "string"}}                # a field may be called "title"


@pytest.mark.parametrize(("cls", "status", "reply", "words"), [
    (ClaudeLLM, 401, {"error": {"message": "bad secret-key"}}, "did not accept the key"),
    (ClaudeLLM, 400, {"error": {"message": "credit balance is too low"}}, "credit balance"),
    (ClaudeLLM, 200, CLAUDE | {"stop_reason": "max_tokens"}, "did not finish"),
    (ClaudeLLM, 200, {}, "can't read"),
    (OpenAILLM, 200, OPENAI | {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, "did not finish"),
    (OpenAILLM, 200, OPENAI | {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]}, "refused"),
    (OpenAILLM, 429, {"error": {"code": "insufficient_quota", "message": "no credit"}}, "no credit"),
])
def test_failures_are_clear_and_never_show_the_key(cls, status, reply, words):
    llm, seen = make(cls, (status, reply))
    with pytest.raises(LLMUnavailable, match=words) as error:
        llm.generate("Q")
    assert "secret-key" not in str(error.value) and len(seen) == 1


def test_a_busy_service_is_asked_again(monkeypatch):
    monkeypatch.setattr(online.time, "sleep", lambda seconds: None)
    llm, seen = make(ClaudeLLM, (529, {}), (429, {}), (200, CLAUDE))
    assert llm.generate("Q").text == '{"a": 1}' and len(seen) == 3


def test_choices_open_the_right_ai(monkeypatch):
    settings = Settings(_env_file=None, llm_model="gpt-oss:20b", anthropic_api_key="k", openai_api_key=None)
    assert [c.name for c in choices.choices(settings)] == ["Light", "Balanced", "Large", "Your own", "Claude", "OpenAI"]
    assert isinstance(choices.open_llm(settings, "gpt-oss:20b"), OllamaLLM)          # local, whatever its name
    assert isinstance(choices.open_llm(settings, settings.claude_model), ClaudeLLM)
    with pytest.raises(LLMUnavailable, match="OPENAI_API_KEY"):
        choices.open_llm(settings, settings.openai_model)

    monkeypatch.setattr(choices, "_ollama", lambda settings: ({"qwen2.5:7b"}, 5e9))
    monkeypatch.setattr(choices, "_free_memory", lambda: 2e9)
    light, balanced, large, *_ = choices.describe(settings)
    assert light["download"] and "qwen2.5:3b" in light["missing"]
    assert balanced["missing"] is None and not balanced["download"]
    assert balanced["warning"] is None and "7.0 GB is free" in large["warning"]
