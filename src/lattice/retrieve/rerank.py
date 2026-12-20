"""Cross-encoder reranking: read the question and each passage together, score how well they match."""

from pathlib import Path
from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastReranker:
    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder   # pip install -e ".[rag]"

        self._model = TextCrossEncoder(model_name, cache_dir=str(cache_dir) if cache_dir else None)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, texts)] if texts else []
