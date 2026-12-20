"""Retrieval evaluation: did the right page come back, and how high? (recall@k and MRR)"""

import json
from pathlib import Path

from pydantic import BaseModel

from lattice.retrieve.hybrid import Mode, Retriever


class EvalQuestion(BaseModel):
    question: str
    doc_id: str
    page: int                      # page where the answer is printed


class EvalResult(BaseModel):
    setting: str
    n: int
    recall_at_k: float
    mrr: float
    k: int


def load_questions(path: Path) -> list[EvalQuestion]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [EvalQuestion.model_validate(json.loads(line)) for line in lines if line.strip()]


def evaluate(retriever: Retriever, questions: list[EvalQuestion], *, mode: Mode, rerank: bool = False,
             k: int = 5, depth: int = 10) -> EvalResult:
    hits_at_k, reciprocal = 0, 0.0
    for q in questions:
        hits = retriever.search(q.question, k=depth, mode=mode, rerank=rerank)
        rank = next((i for i, h in enumerate(hits, start=1)
                     if h.chunk.doc_id == q.doc_id and h.chunk.page_no == q.page), None)
        if rank is not None:
            reciprocal += 1.0 / rank
            hits_at_k += rank <= k
    n = max(len(questions), 1)
    return EvalResult(setting=mode + (" + rerank" if rerank else ""), n=len(questions),
                      recall_at_k=hits_at_k / n, mrr=reciprocal / n, k=k)


def markdown_table(results: list[EvalResult]) -> str:
    k = results[0].k if results else 5
    rows = [f"| Setting | Questions | Recall@{k} | MRR |", "| --- | --- | --- | --- |"]
    rows += [f"| {r.setting} | {r.n} | {r.recall_at_k:.2f} | {r.mrr:.2f} |" for r in results]
    return "\n".join(rows)
