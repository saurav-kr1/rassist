"""Claude and OpenAI over the internet. Used only after the user has chosen one of them on the page."""

import logging
import time

import httpx
from pydantic import SecretStr

from lattice.errors import LLMUnavailable
from lattice.llm.base import LLMReply

logger = logging.getLogger(__name__)

MAX_TOKENS = 16_000            # these models think before they write, and the thinking counts too
RETRIES = 2                    # when the service is busy
MAX_WAIT = 20.0


def strict_schema(schema: dict) -> dict:
    """The same JSON schema in the form both services accept: every field required, and no other fields."""
    out = {}
    for key, value in schema.items():
        if key in ("title", "default"):
            continue
        if key == "maxItems":                                 # Claude refuses this rule, so say it in words
            out["description"] = f"{schema.get('description', '')} At most {value} items.".strip()
        elif key in ("properties", "$defs"):                  # here the keys are names, not rules
            out[key] = {name: strict_schema(part) for name, part in value.items()}
        elif isinstance(value, dict):
            out[key] = strict_schema(value)
        elif key == "anyOf":
            out[key] = [strict_schema(part) for part in value]
        else:
            out.setdefault(key, value)
    if "properties" in out:
        out |= {"required": list(out["properties"]), "additionalProperties": False}
    return out


class _OnlineLLM:
    name = key_name = base_url = path = ""

    def __init__(self, key: SecretStr | None, model: str, *, timeout: float = 180.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        if not key:
            raise LLMUnavailable(f"{self.name} needs a key. Add {self.key_name}=your-key to .env and restart Lattice.")
        self.model = model
        self._http = httpx.Client(base_url=self.base_url, headers=self._headers(key.get_secret_value().strip()),
                                  timeout=httpx.Timeout(timeout, connect=10.0), transport=transport)

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.0,
                 json_schema: dict | None = None) -> LLMReply:
        """`temperature` is not sent: the newest models refuse it."""
        started = time.perf_counter()
        data = self._post(self._body(prompt, system, strict_schema(json_schema) if json_schema else None))
        try:
            text, tokens = self._text(data), data["usage"]
            return LLMReply(text=text.strip(), prompt_tokens=tokens["input_tokens"],
                            output_tokens=tokens["output_tokens"], seconds=time.perf_counter() - started)
        except (KeyError, TypeError) as error:
            raise LLMUnavailable(f"{self.name} sent a reply Lattice can't read") from error

    def _post(self, body: dict) -> dict:
        for attempt in range(RETRIES + 1):
            try:
                response = self._http.post(self.path, json=body)
            except httpx.TimeoutException as error:
                raise LLMUnavailable(f"{self.name} took too long to reply") from error
            except httpx.TransportError as error:
                raise LLMUnavailable(f"Could not reach {self.name}. Is the internet working?") from error
            code, message = _error(response)
            busy = response.status_code >= 500 or response.status_code == 429 and code != "insufficient_quota"
            if not busy or attempt == RETRIES:
                break
            time.sleep(_wait(response, attempt))
        if response.status_code == 401:                       # its message can repeat part of the key: don't show it
            raise LLMUnavailable(f"{self.name} did not accept the key. Check {self.key_name} in .env.")
        if response.status_code == 404:
            raise LLMUnavailable(f"{self.name} does not know the model {self.model!r}")
        if response.status_code != 200:
            raise LLMUnavailable(f"{self.name} refused the request ({response.status_code}). {message[:200]}".strip())
        try:
            return response.json()
        except ValueError as error:
            raise LLMUnavailable(f"{self.name} sent a reply Lattice can't read") from error

    def _headers(self, key: str) -> dict:
        return {"Authorization": f"Bearer {key}"}

    def _body(self, prompt: str, system: str | None, schema: dict | None) -> dict:
        raise NotImplementedError

    def _text(self, data: dict) -> str:
        raise NotImplementedError

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ClaudeLLM(_OnlineLLM):
    name, key_name = "Claude", "ANTHROPIC_API_KEY"
    base_url, path = "https://api.anthropic.com", "/v1/messages"

    def _headers(self, key: str) -> dict:
        return super()._headers(key) | {"anthropic-version": "2026-10-21"}

    def _body(self, prompt, system, schema):
        body = {"model": self.model, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": prompt}]}
        if system:
            body["system"] = system
        if schema:
            body["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        return body

    def _text(self, data):
        if data["stop_reason"] != "end_turn":
            raise LLMUnavailable(f"Claude did not finish its reply ({data['stop_reason']})")
        return "".join(part["text"] for part in data["content"] if part["type"] == "text")


class OpenAILLM(_OnlineLLM):
    name, key_name = "OpenAI", "OPENAI_API_KEY"
    base_url, path = "https://api.openai.com", "/v1/responses"

    def _body(self, prompt, system, schema):
        body = {"model": self.model, "max_output_tokens": MAX_TOKENS, "store": False,
                "input": [{"role": "user", "content": prompt}]}
        if system:
            body["instructions"] = system
        if schema:
            body["text"] = {"format": {"type": "json_schema", "name": "reply", "schema": schema, "strict": True}}
        return body

    def _text(self, data):
        if data["status"] != "completed":
            reason = (data.get("incomplete_details") or {}).get("reason", data["status"])
            raise LLMUnavailable(f"OpenAI did not finish its reply ({reason})")
        parts = [part for item in data["output"] if item["type"] == "message" for part in item["content"]]
        if any(part["type"] == "refusal" for part in parts):
            raise LLMUnavailable("OpenAI refused to answer")
        return "".join(part["text"] for part in parts if part["type"] == "output_text")


def _error(response: httpx.Response) -> tuple[str, str]:
    """(code, message) of a failed request."""
    if response.status_code == 200:
        return "", ""
    try:
        error = response.json()["error"]
        return str(error.get("code") or ""), str(error.get("message") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return "", ""


def _wait(response: httpx.Response, attempt: int) -> float:
    try:
        return max(0.0, min(float(response.headers["Retry-After"]), MAX_WAIT))
    except (KeyError, ValueError):
        return 2.0 ** attempt
