import logging
import time

import httpx

from lattice.config import get_settings
from lattice.errors import LLMUnavailable
from lattice.llm.base import LLMReply

logger = logging.getLogger(__name__)

MAX_JSON_TOKENS = 800          # a small model can get stuck repeating itself until the request times out


class OllamaLLM:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.llm_model
        self._http = httpx.Client(
            base_url=base_url or settings.llm_base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            transport=transport,
        )

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        json_schema: dict | None = None,
    ) -> LLMReply:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_schema is not None:
            body["format"] = json_schema      # Ollama constrains its output to this JSON schema
            body["options"]["num_predict"] = MAX_JSON_TOKENS
        logger.debug("LLM call: model=%s, temperature=%s", self.model, temperature)

        started = time.perf_counter()
        try:
            response = self._http.post("/api/chat", json=body)
        except httpx.ReadTimeout as error:
            raise LLMUnavailable("The AI took too long to reply") from error
        except httpx.TransportError as error:
            raise LLMUnavailable(
                "Could not reach Ollama. Is it running? Try: ollama list"
            ) from error

        if response.status_code == 404:
            raise LLMUnavailable(
                f"Model {self.model!r} not found. Try: ollama pull {self.model}"
            )
        if response.status_code != 200:
            raise LLMUnavailable(f"Ollama returned HTTP {response.status_code}")

        data = response.json()
        return LLMReply(
            text=data["message"]["content"].strip(),
            prompt_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            seconds=time.perf_counter() - started,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "OllamaLLM":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
