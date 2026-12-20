"""Small fakes so RAG tests run with no internet, no model downloads and no Ollama."""

import hashlib
import re
from pathlib import Path

import numpy as np

from lattice.ingest.chunker import approx_tokens
from lattice.llm.base import LLMReply


class FakeEmbedder:
    """Bag-of-words hashed into 64 numbers: texts sharing words get similar vectors."""

    dim = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text):
        return self._vec(text)

    def count_tokens(self, text):
        return approx_tokens(text)


class FakeReranker:
    """Scores a passage by how many query words it contains."""

    def score(self, query, texts):
        words = set(re.findall(r"\w+", query.lower()))
        return [float(len(words & set(re.findall(r"\w+", t.lower())))) for t in texts]


class FakeLLM:
    """Returns the queued replies in order and records every prompt."""

    model = "fake"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.schemas: list = []

    def generate(self, prompt, *, system=None, temperature=0.0, json_schema=None):
        self.prompts.append(prompt)
        self.schemas.append(json_schema)
        return LLMReply(text=self.replies.pop(0), prompt_tokens=1, output_tokens=1, seconds=0.0)


def make_pdf(path: Path, pages: list[dict]) -> Path:
    """Write a test PDF. Each page dict: {"left": str, "right": str, "full": str, "header": str, "top": float}."""
    import pymupdf

    doc = pymupdf.open()
    for spec in pages:
        page = doc.new_page(width=595, height=842)
        top = spec.get("top", 90)
        if spec.get("header"):
            page.insert_textbox(pymupdf.Rect(50, 20, 545, 40), spec["header"], fontsize=8)
        if spec.get("full"):
            page.insert_textbox(pymupdf.Rect(50, top, 545, top + 60), spec["full"], fontsize=10)
            top += 70
        if spec.get("left"):
            page.insert_textbox(pymupdf.Rect(50, top, 290, 780), spec["left"], fontsize=9)
        if spec.get("right"):
            page.insert_textbox(pymupdf.Rect(305, top, 545, 780), spec["right"], fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path
