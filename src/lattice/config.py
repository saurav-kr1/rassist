from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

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