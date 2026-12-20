"""Text -> vectors. FastEmbedder runs bge-small locally on the CPU (ONNX, no PyTorch)."""

from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def count_tokens(self, text: str) -> int: ...


class FastEmbedder:
    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from fastembed import TextEmbedding          # optional dependency: pip install -e ".[rag]"

        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir) if cache_dir else None)
        self.dim = len(self.embed_query("dimension check"))

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.asarray(list(self._model.passage_embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)

    def count_tokens(self, text: str) -> int:
        return int(self._model.token_count(text))
