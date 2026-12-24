"""Remembers checked answers, so the same question again needs no AI."""

import hashlib
import json
import logging
from pathlib import Path

from lattice.answer.answer import ANSWER_VERSION, Answer
from lattice.store.db import Store

logger = logging.getLogger(__name__)

MAX_KEPT = 200


class AnswerMemory:
    def __init__(self, path: Path) -> None:
        self._path = path

    @staticmethod
    def key(question: str, store: Store, model: str, k: int = 20) -> str:
        """Changes with the papers, the AI model and the code, so an outdated answer is never found."""
        papers = [(d["doc_id"], d["version"], d["indexed_at"]) for d in store.documents()]
        words = " ".join(question.casefold().split()).rstrip(" ?.!")
        return hashlib.sha256(json.dumps([words, papers, model, k, ANSWER_VERSION]).encode()).hexdigest()

    def _all(self) -> dict:
        try:
            kept = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):                         # none yet, or damaged: start again
            return {}
        return kept if isinstance(kept, dict) else {}

    def get(self, key: str) -> Answer | None:
        found = self._all().get(key)
        return Answer.model_validate(found) if found else None

    def put(self, key: str, answer: Answer) -> None:
        kept = self._all()
        kept[key] = answer.model_dump()
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(dict(list(kept.items())[-MAX_KEPT:])), encoding="utf-8")
        except OSError as error:
            logger.warning("Could not remember the answer: %s", error)
