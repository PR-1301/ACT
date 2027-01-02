"""Environment-based configuration for the local Carbon Bridge / ACT backend API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_SERVER_ROOT = Path(__file__).resolve().parents[3]


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return ["http://localhost:5173", "http://127.0.0.1:5173"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class BackendSettings(BaseModel):
    """Runtime settings for FastAPI + MongoDB + remote GPU inference bridge."""

    store_backend: Literal["mongo", "memory"] = "mongo"
    mongodb_uri: str | None = Field(default=None, repr=False)
    mongodb_db_name: str = Field(default="carbon_iq", min_length=1)
    upload_storage_dir: Path = Field(default_factory=lambda: DEFAULT_SERVER_ROOT / "uploads")
    inference_base_url: str | None = None
    inference_api_key: str | None = Field(default=None, repr=False)
    inference_timeout_seconds: float = Field(default=60.0, gt=0.0)
    emission_factors_path: str | None = None
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    max_upload_size_mb: int = Field(default=20, gt=0)
    max_pdf_pages: int = Field(default=20, gt=0)
    pdf_dpi: int = Field(default=200, gt=0)

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @classmethod
    def from_env(cls) -> BackendSettings:
        """Load settings from process environment variables."""
        raw_backend = os.getenv("ACT_STORE_BACKEND", "mongo").strip().lower()
        store_backend: Literal["mongo", "memory"] = (
            "memory" if raw_backend == "memory" else "mongo"
        )
        raw_upload_dir = os.getenv("UPLOAD_STORAGE_DIR", "").strip()
        upload_dir = (
            Path(raw_upload_dir)
            if raw_upload_dir
            else DEFAULT_SERVER_ROOT / "uploads"
        )
        if not upload_dir.is_absolute():
            upload_dir = DEFAULT_SERVER_ROOT / upload_dir

        return cls(
            store_backend=store_backend,
            mongodb_uri=os.getenv("MONGODB_URI") or None,
            mongodb_db_name=os.getenv("MONGODB_DB_NAME", "carbon_iq").strip() or "carbon_iq",
            upload_storage_dir=upload_dir,
            inference_base_url=os.getenv("ACT_INFERENCE_BASE_URL") or None,
            inference_api_key=os.getenv("ACT_INFERENCE_API_KEY") or None,
            inference_timeout_seconds=float(os.getenv("ACT_INFERENCE_TIMEOUT_SECONDS", "60")),
            emission_factors_path=os.getenv("EMISSION_FACTORS_PATH") or None,
            cors_origins=_parse_cors_origins(os.getenv("CORS_ORIGINS")),
            max_upload_size_mb=int(os.getenv("MAX_UPLOAD_SIZE_MB", "20")),
            max_pdf_pages=int(os.getenv("MAX_PDF_PAGES", "20")),
            pdf_dpi=int(os.getenv("PDF_DPI", "200")),
        )
