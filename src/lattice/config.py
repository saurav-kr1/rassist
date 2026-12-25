from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    cache_path: Path = Path("data/cache.sqlite")
    cache_ttl_hours: int = 168
    scopus_api_key: SecretStr | None = None
    openalex_api_key: SecretStr | None = None
    brave_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None
    zotero_api_key: SecretStr | None = None
    zotero_library_id: str | None = None
    contact_email: str | None = None      # Unpaywall asks for this
    log_level: str = "INFO"

    # Language model (Ollama)
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b"

    # Online AI, used only if the user chooses it on the page
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    claude_model: str = "claude-haiku-5-5"
    openai_model: str = "gpt-6-luna"

    # RAG engine
    index_dir: Path = Path("data/index")          # SQLite + LanceDB live here
    model_dir: Path = Path("data/models")         # downloaded embedding / reranker models
    papers_dir: Path = Path("data/papers")        # default folder for `lattice index --folder`
    columns_dir: Path = Path("data/columns")      # column sets made with `lattice columns`
    answers_path: Path = Path("data/answers.json")  # checked answers, kept for when a question is repeated
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    chunk_tokens: int = 400
    chunk_overlap_tokens: int = 60

    # Zotero desktop (read through the local API, no key needed)
    zotero_local_url: str = "http://localhost:23119/api"
    zotero_storage: Path = Path.home() / "Zotero" / "storage"
    zotero_collection: str | None = None          # collection key; empty = whole library


@lru_cache
def get_settings() -> Settings:
    return Settings()
