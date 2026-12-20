"""Application configuration.

Settings are read from environment variables with the ``DOCUSTRUCT_`` prefix
and, optionally, from a local ``.env`` file. The defaults are safe for a
single-user local installation bound to loopback.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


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

    # Document input limits
    max_upload_bytes: int = 15 * 1024 * 1024
    max_pdf_pages: int = 20
    max_image_pixels: int = 40_000_000
    pdf_render_dpi: int = 200
    max_render_dpi: int = 300

    # OCR
    ocr_engine: str = "rapidocr"
    ocr_language: str = "en"
    ocr_max_side: int = 2600
    tesseract_cmd: str = "tesseract"
    tessdata_prefix: str | None = None

    # Preprocessing
    analysis_max_side: int = 1200
    preprocess_target_min_side: int = 1400
    preprocess_max_side: int = 3000

    # Local model cache (ignored by Git). Resolved from the repository root so
    # the API behaves the same whether it is started from backend/ or the root.
    model_cache_dir: str = str(_PROJECT_ROOT / "model-cache")

    # Document classification (Phase 4)
    classification_model_dir: str = str(_PROJECT_ROOT / "model-cache" / "classification")
    classification_review_threshold: float = 0.55
    classification_margin_threshold: float = 0.08
    classification_max_text_chars: int = 200_000

    # Structured extraction and financial validation (Phase 5)
    extraction_confidence_threshold: float = 0.60
    extraction_money_tolerance: float = 0.02
    extraction_max_line_items: int = 500

    # Local persistence and export (Phase 6). Uploaded documents and the
    # SQLite database live under ignored local storage by default.
    storage_dir: str = str(_PROJECT_ROOT / "storage")
    database_url: str = f"sqlite:///{_PROJECT_ROOT / 'storage' / 'docustruct.db'}"
    max_export_documents: int = 5000
    max_page_size: int = 100

    # Expansion foundations (E02 / #11). Defaults preserve existing offline,
    # localhost-only MVP behavior. New pipelines remain opt-in until implemented.
    schema_migrations_enabled: bool = True
    enable_template_extraction: bool = False
    enable_handwriting_ocr: bool = False
    enable_training_workflows: bool = False

    # Optional handwriting OCR adapter (E10 / #19). Offline CPU only; weights
    # live in the ignored local model cache and are not committed.
    handwriting_model_dir: str = str(
        _PROJECT_ROOT / "model-cache" / "handwriting" / "trocr-small-handwritten"
    )
    handwriting_confidence_threshold: float = 0.65
    handwriting_printed_confidence_threshold: float = 0.80
    handwriting_max_new_tokens: int = 64
    handwriting_max_lines: int = 100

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
