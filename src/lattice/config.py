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
    contact_email: str | None = None      # Unpaywall ask for this
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()