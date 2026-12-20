"""Keyword + vector search fused with Reciprocal Rank Fusion, then optional reranking."""

import logging
from typing import Literal

from pydantic import BaseModel

from lattice.ingest.models import Chunk
from lattice.retrieve.embed import Embedder
from lattice.retrieve.rerank import Reranker
from lattice.store.db import Store
from lattice.store.vectors import VectorStore

logger = logging.getLogger(__name__)

Mode = Literal["keyword", "vector", "hybrid"]
RRF_K = 60


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(id) = sum over lists of 1 / (k + rank). Uses ranks, not raw scores."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Hit(BaseModel):
    chunk: Chunk
    score: float                       # fused score, or reranker score when reranked
    keyword_rank: int | None = None    # 1-based rank in the keyword list, if present
    vector_rank: int | None = None
    reranked: bool = False


class Retriever:
    def __init__(self, store: Store, embedder: Embedder | None, vectors: VectorStore | None,
                 reranker: Reranker | None = None) -> None:
        self.store, self.embedder, self.vectors, self.reranker = store, embedder, vectors, reranker

    def search(self, query: str, *, k: int = 5, mode: Mode = "hybrid", rerank: bool = False,
               doc_id: str | None = None, candidates: int = 30) -> list[Hit]:
        keyword: list[str] = []
        vector: list[str] = []
        if mode in ("keyword", "hybrid"):
            keyword = [cid for cid, _ in self.store.keyword_search(query, candidates, doc_id)]
        if mode in ("vector", "hybrid"):
            if self.embedder is None or self.vectors is None:
                raise ValueError("vector search needs an embedder and a vector store")
            vector = [cid for cid, _ in self.vectors.search(self.embedder.embed_query(query), candidates, doc_id)]

        if mode == "keyword":
            ranked = [(cid, 1.0 / (RRF_K + r)) for r, cid in enumerate(keyword, start=1)]
        elif mode == "vector":
            ranked = [(cid, 1.0 / (RRF_K + r)) for r, cid in enumerate(vector, start=1)]
        else:
            ranked = rrf([keyword, vector])
        ranked = ranked[:candidates]

        chunks = self.store.chunks([cid for cid, _ in ranked])
        kw_rank = {cid: r for r, cid in enumerate(keyword, start=1)}
        vec_rank = {cid: r for r, cid in enumerate(vector, start=1)}
        hits = [Hit(chunk=chunks[cid], score=s, keyword_rank=kw_rank.get(cid), vector_rank=vec_rank.get(cid))
                for cid, s in ranked if cid in chunks]

        if rerank and self.reranker and hits:
            scores = self.reranker.score(query, [h.chunk.text for h in hits])
            for hit, s in zip(hits, scores):
                hit.score, hit.reranked = s, True
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
