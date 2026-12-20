from typing import Protocol

from pydantic import BaseModel


class LLMReply(BaseModel):
    text: str
    prompt_tokens: int      # how many tokens the model read
    output_tokens: int      # how many tokens it wrote
    seconds: float


class LLMProvider(Protocol):
    """Anything that can turn a prompt into an LLMReply (Ollama now, a cloud API later)."""

    model: str

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        json_schema: dict | None = None,
    ) -> LLMReply: ...
