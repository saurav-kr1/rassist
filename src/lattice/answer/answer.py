"""Library-level question -> the exact sentences that answer it.

The fast reranker finds likely sentences in the papers; the LLM then checks each one, and only those that
pass are ever returned. The LLM writes nothing that is shown.
"""

from collections.abc import Callable

from pydantic import BaseModel

from lattice.errors import StructuredOutputError
from lattice.llm.base import LLMProvider
from lattice.llm.structured import generate_json
from lattice.retrieve.hybrid import Retriever
from lattice.retrieve.sentences import find_candidates, relevant
from lattice.store.db import Store
from lattice.trust.quote import QuoteCheck, check_quote

ANSWER_VERSION = "answer-v3"              # change it when answers would change: remembered ones are then redone

JUDGE = (
    "You check search results. Say whether the sentence answers the question, fully or partly. First say in a few "
    "words what the sentence tells the reader (sentence_says). Then set answers to true only if that is what the "
    "question asks. Set it to false if it is about a different material, method, quantity or condition than the "
    "question names, if it only mentions the topic, or if it only announces that something was studied. "
    "A sentence that gives the answer and also adds a condition or detail the question does not name, such as a "
    "discharge rate, still answers it. So does a sentence that gives only one part of the answer, such as one "
    "advantage, one effect or one value: set answers to true."
)

MAX_CHECKS = 8                            # answers the LLM checks, about 6 s each on a laptop


class Verdict(BaseModel):
    sentence_says: str
    answers: bool


class AnswerQuote(BaseModel):
    doc_id: str
    title: str
    check: QuoteCheck                     # holds the printed text and its page(s)


class Answer(BaseModel):
    quotes: list[AnswerQuote] = []        # checked answers only
    passages: int = 0                     # passages about the question, and from how many papers
    papers: int = 0
    off_topic: int = 0                    # likely sentences that turned out not to answer the question


def answers_question(llm: LLMProvider, question: str, title: str, sentence: str, before: str = "") -> bool:
    """`before` is the text just ahead of the sentence: it can tell which method or material is meant."""
    context = f"Text before the sentence, only to understand it: {before}\n" if before else ""
    prompt = f"Question: {question}\n\nPaper: {title}\n{context}Sentence: {sentence}\n\nReturn the JSON object."
    try:
        return generate_json(llm, prompt, Verdict, system=JUDGE).answers
    except StructuredOutputError:
        return False


def answer_question(question: str, retriever: Retriever, store: Store, llm: LLMProvider, *, k: int = 20,
                    progress: Callable[[Answer, int, int], None] = lambda answer, n, total: None) -> Answer:
    """At most `k` passages are searched. `progress(answer so far, n, total)` is called before check n of total."""
    if retriever.reranker is None:
        raise ValueError("answer_question needs a retriever with a reranker")
    hits = relevant(retriever.search(question, k=k, mode="hybrid", rerank=True))
    answer = Answer(passages=len(hits), papers=len({h.chunk.doc_id for h in hits}))
    candidates = find_candidates(question, hits, store, retriever.reranker, limit=MAX_CHECKS)
    for n, c in enumerate(candidates, start=1):
        progress(answer, n, len(candidates))
        title = (store.document(c.doc_id) or {}).get("title", c.doc_id)
        check = check_quote(store, c.doc_id, c.passage, page=c.page)
        if check.passed and answers_question(llm, question, title, check.printed, c.before):
            answer.quotes.append(AnswerQuote(doc_id=c.doc_id, title=title, check=check))
        else:
            answer.off_topic += 1
    return answer
