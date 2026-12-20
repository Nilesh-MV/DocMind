"""Centralized configuration loaded from .env with safe defaults."""

import json
import os
from pathlib import Path
from dotenv import load_dotenv

# Anchor paths to the repository root (src/docmind/config.py -> 3 levels up)
# so commands work regardless of the caller's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Load local .env overrides explicitly from PROJECT_ROOT rather than relying
# on where the user invoked Python from.
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_var: str, default_relative: str) -> Path:
    """Resolve a path from env relative to PROJECT_ROOT unless already absolute."""
    raw_path = os.getenv(env_var, default_relative)
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


PDF_DIR: Path = _resolve_path("PDF_DIR", "data/pdfs")
INDEX_DIR: Path = _resolve_path("INDEX_DIR", "data/index")
LOG_DIR: Path = _resolve_path("LOG_DIR", "logs")

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K: int = int(os.getenv("TOP_K", "5"))
MIN_PAGE_CHARS: int = int(os.getenv("MIN_PAGE_CHARS", "50"))

ALLOWED_RETRIEVAL_MODES: tuple[str, ...] = ("dense", "hybrid")


def validate_retrieval_mode(mode: str | None) -> str:
    """Validate and normalize RETRIEVAL_MODE to one of dense or hybrid."""
    normalized = (mode or "").strip().lower()
    if normalized not in ALLOWED_RETRIEVAL_MODES:
        allowed = ", ".join(ALLOWED_RETRIEVAL_MODES)
        raise ValueError(
            f"Invalid RETRIEVAL_MODE {mode!r}. Allowed values: {allowed}."
        )
    return normalized


RETRIEVAL_MODE: str = validate_retrieval_mode(os.getenv("RETRIEVAL_MODE", "hybrid"))

EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Prepending the company name during embedding helps distinguish similar
# financial sections across reports without altering the stored chunk text.
USE_COMPANY_PREFIX: bool = os.getenv("USE_COMPANY_PREFIX", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

_DEFAULT_COMPANY_LABELS: dict[str, str] = {
    "DMART": "DMart (Avenue Supermarts)",
    "NYKAA": "Nykaa (FSN E-Commerce)",
    "TRENT": "Trent",
}
_raw_company_labels = os.getenv("COMPANY_LABELS")
COMPANY_LABELS: dict[str, str] = (
    json.loads(_raw_company_labels)
    if _raw_company_labels
    else dict(_DEFAULT_COMPANY_LABELS)
)


def company_label(doc: str) -> str:
    """Map a PDF filename's first word to a readable company name, or keep it."""
    parts = Path(doc).stem.split()
    first_word = parts[0].upper() if parts else ""
    return COMPANY_LABELS.get(first_word, first_word)

# Read the API key and model solely from the environment with no default so
# secrets stay out of code; presence checks happen in require_api_key() and
# require_llm_model() rather than at import time so offline steps still run.
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini")
LLM_MODEL: str | None = os.getenv("LLM_MODEL")
LLM_TIMEOUT_SECONDS: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "3"))
LLM_API_KEY: str | None = os.getenv("LLM_API_KEY")

# FastAPI server defaults (bind locally by default because there is no auth yet).
API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
MAX_QUESTION_CHARS: int = int(os.getenv("MAX_QUESTION_CHARS", "500"))

_PLACEHOLDER_API_KEY = "your_api_key_here"


def require_api_key() -> str:
    """Return LLM_API_KEY or raise if it is missing, empty, or still the placeholder."""
    if not LLM_API_KEY or not LLM_API_KEY.strip() or LLM_API_KEY.strip() == _PLACEHOLDER_API_KEY:
        raise RuntimeError(
            "LLM_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    return LLM_API_KEY


def require_llm_model() -> str:
    """Return LLM_MODEL or raise if it is missing or empty."""
    if not LLM_MODEL or not LLM_MODEL.strip():
        raise RuntimeError(
            "LLM_MODEL is not set. Add LLM_MODEL to your .env file."
        )
    return LLM_MODEL.strip()
