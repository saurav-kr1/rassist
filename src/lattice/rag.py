"""Build the RAG components from settings. Heavy libraries load only when a command needs them."""

from lattice.config import Settings
from lattice.errors import RAGNotReady
from lattice.store.db import Store

INSTALL_HINT = 'RAG packages are missing. Install them with: pip install -e ".[rag]"'


def open_store(settings: Settings) -> Store:
    return Store(settings.index_dir / "lattice.db")


def load_embedder(settings: Settings):
    try:
        from lattice.retrieve.embed import FastEmbedder
        return FastEmbedder(settings.embed_model, cache_dir=settings.model_dir)
    except ImportError as error:
        raise RAGNotReady(INSTALL_HINT) from error


def open_vectors(settings: Settings, dim: int):
    try:
        from lattice.store.vectors import LanceVectorStore
        return LanceVectorStore(settings.index_dir / "lancedb", dim)
    except ImportError as error:
        raise RAGNotReady(INSTALL_HINT) from error


def load_reranker(settings: Settings):
    try:
        from lattice.retrieve.rerank import FastReranker
        return FastReranker(settings.rerank_model, cache_dir=settings.model_dir)
    except ImportError as error:
        raise RAGNotReady(INSTALL_HINT) from error


def make_retriever(settings: Settings, *, rerank: bool = False):
    from lattice.retrieve.hybrid import Retriever

    store = open_store(settings)
    if not store.doc_ids():
        raise RAGNotReady("Nothing is indexed yet. Run: lattice index --folder data/papers  (or --zotero)")
    embedder = load_embedder(settings)
    vectors = open_vectors(settings, embedder.dim)
    reranker = load_reranker(settings) if rerank else None
    return Retriever(store, embedder, vectors, reranker)
