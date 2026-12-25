"""The AIs the user can choose from, with facts only. Accuracy goes here once it has been measured."""

from pathlib import Path

import httpx
from pydantic import BaseModel

from lattice.config import Settings
from lattice.llm.base import LLMProvider
from lattice.llm.ollama import OllamaLLM
from lattice.llm.online import ClaudeLLM, OpenAILLM

GB = 1e9
NOT_MEASURED = "Accuracy not measured yet."
ONLINE = {"claude": ClaudeLLM, "openai": OpenAILLM}


class Choice(BaseModel):
    model: str                         # also its id
    name: str
    maker: str = "ollama"              # or "claude", "openai"
    good: str
    bad: str
    tested: str = NOT_MEASURED
    recommended: bool = False
    size_gb: float | None = None       # the download; it needs at least this much memory

    @property
    def online(self) -> bool:
        return self.maker in ONLINE


LOCAL = [
    Choice(model="qwen2.5:3b", name="Light", size_gb=1.9,
           good="Free and private. The smallest download and the least memory of the three.",
           bad="Uses this computer's memory and processor."),
    Choice(model="qwen2.5:7b", name="Balanced", size_gb=4.7, recommended=True,
           good="Free and private. Lattice was built and tried out with this one.",
           bad="Needs about 5 GB of free memory. Took about a minute per table cell on a laptop without a graphics card."),
    Choice(model="qwen2.5:14b", name="Large", size_gb=9.0,
           good="Free and private.",
           bad="Needs more than 9 GB of free memory, too much for many laptops."),
]
PRICES = {                             # US dollars per million tokens (read, written), checked December 2026
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-6-luna": (0.10, 0.50),
}


def choices(settings: Settings) -> list[Choice]:
    found = [*LOCAL]
    if settings.llm_model not in {c.model for c in LOCAL}:
        found.append(Choice(model=settings.llm_model, name="Your own", good="Free and private. Set as LLM_MODEL in .env.",
                            bad="Lattice knows nothing about this model."))
    for maker, name, model in (("claude", "Claude", settings.claude_model), ("openai", "OpenAI", settings.openai_model)):
        price = "Costs money: see the company's price list."
        if model in PRICES:
            price = "Costs ${:.2f} per million tokens read and ${:.2f} per million written (December 2026).".format(*PRICES[model])
        found.append(Choice(model=model, name=name, maker=maker, good="Uses almost none of this computer's memory.",
                            bad=f"Sends parts of your papers to {name}. {price} Needs internet and your own key."))
    return found


def find(settings: Settings, model: str) -> Choice | None:
    return next((c for c in choices(settings) if c.model == model), None)


def open_llm(settings: Settings, model: str) -> LLMProvider:
    choice = find(settings, model)
    if choice and choice.online:
        return ONLINE[choice.maker](_key(settings, choice), model)
    return OllamaLLM(settings.llm_base_url, model)


def describe(settings: Settings) -> list[dict]:
    """Every choice, with `missing`: what to do before it can be used, `download`: Lattice can
    download it, and `warning`: not enough free memory."""
    installed, loaded = _ollama(settings)
    free = _free_memory()
    if free is not None:
        free += loaded                                        # Ollama gives this back when it changes model
    return [c.model_dump() | {"online": c.online, "missing": _missing(settings, c, installed),
                              "download": not c.online and installed is not None and _missing(settings, c, installed) is not None,
                              "warning": _too_big(c, free)} for c in choices(settings)]


def problem(settings: Settings, model: str) -> str | None:
    """Why this AI can't be used right now, in words the user can act on."""
    choice = find(settings, model)
    if choice and choice.online:
        return _missing(settings, choice, None)
    return _missing(settings, Choice(model=model, name="", good="", bad=""), _ollama(settings)[0])


def _missing(settings: Settings, choice: Choice, installed: set[str] | None) -> str | None:
    if choice.online:
        maker = ONLINE[choice.maker]
        return None if _key(settings, choice) else (
            f"{maker.name} needs a key. Add {maker.key_name}=your-key to the .env file, then start Lattice again.")
    if installed is None:
        return "The AI (Ollama) is not running. Start it with: ollama serve"
    wanted = choice.model if ":" in choice.model else f"{choice.model}:latest"
    return None if wanted in installed else (
        f"The AI model {choice.model} is not downloaded yet. Click the AI button at the top right to download it.")


def _key(settings: Settings, choice: Choice):
    return settings.anthropic_api_key if choice.maker == "claude" else settings.openai_api_key


def _too_big(choice: Choice, free: float | None) -> str | None:
    if free is None or choice.size_gb is None or choice.size_gb * GB < free:
        return None
    return f"May be too big right now: it needs more than {choice.size_gb:g} GB of memory and {free / GB:.1f} GB is free."


def _ollama(settings: Settings) -> tuple[set[str] | None, float]:
    """The installed models (None: Ollama is not running) and the memory the loaded ones use."""
    try:
        tags = httpx.get(f"{settings.llm_base_url}/api/tags", timeout=2.0).json()
        installed = {m["name"] for m in tags["models"]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None, 0.0
    try:
        running = httpx.get(f"{settings.llm_base_url}/api/ps", timeout=2.0).json()["models"]
        return installed, float(sum(m["size"] - m.get("size_vram", 0) for m in running))
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return installed, 0.0


def _free_memory() -> float | None:
    """In bytes. Only Linux tells it this simply; elsewhere there is no warning."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None
