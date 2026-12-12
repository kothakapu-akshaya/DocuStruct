"""Application configuration.

Settings are read from environment variables with the ``DOCUSTRUCT_`` prefix
and, optionally, from a local ``.env`` file. The defaults are safe for a
single-user local installation bound to loopback.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the DocuStruct API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="DOCUSTRUCT_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocuStruct API"
    version: str = "0.1.0"
    api_prefix: str = "/api"

    host: str = "127.0.0.1"
    port: int = 8000

    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ]
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached settings instance."""

    return Settings()
