"""Ask the LLM for JSON that matches a pydantic model, and retry when it doesn't."""

import logging
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from lattice.errors import StructuredOutputError
from lattice.llm.base import LLMProvider

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> str:
    """Strip ``` fences and any words around the outermost {...} object."""
    text = _FENCE.sub("", text.strip())
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


def generate_json(
    llm: LLMProvider,
    prompt: str,
    model_cls: type[T],
    *,
    system: str | None = None,
    retries: int = 2,
) -> T:
    """Return a valid `model_cls` object, or raise StructuredOutputError after `retries` retries."""
    schema = model_cls.model_json_schema()
    attempt_prompt = prompt
    last_error = ""
    for attempt in range(retries + 1):
        reply = llm.generate(attempt_prompt, system=system, temperature=0.0, json_schema=schema)
        try:
            return model_cls.model_validate_json(extract_json(reply.text))
        except ValidationError as error:
            last_error = str(error).splitlines()[0]
            logger.warning("Invalid JSON from LLM (attempt %d): %s", attempt + 1, last_error)
            attempt_prompt = (
                f"{prompt}\n\nYour previous reply was not valid ({last_error}). "
                "Reply with one JSON object that matches the schema, and nothing else."
            )
    raise StructuredOutputError(f"No valid JSON after {retries + 1} tries: {last_error}")
