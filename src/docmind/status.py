"""Shared read-only status checks for the vector index and LLM configuration."""

import json

from docmind import config


def index_status() -> tuple[bool, int | None, str | None]:
    """Check index files and meta.json without loading embeddings or FAISS weights."""
    index_dir = config.INDEX_DIR
    index_path = index_dir / "index.faiss"
    chunks_path = index_dir / "chunks.json"
    meta_path = index_dir / "meta.json"
    if not (index_path.exists() and chunks_path.exists() and meta_path.exists()):
        return False, None, None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, None, None

    if meta.get("embedding_model") != config.EMBEDDING_MODEL:
        return False, None, None

    return True, meta.get("chunk_count"), meta.get("created_at")


def llm_status() -> tuple[bool, str | None]:
    """Return whether LLM_API_KEY is valid (never the key) and the configured LLM_MODEL."""
    try:
        config.require_api_key()
        key_ok = True
    except RuntimeError:
        key_ok = False
    model = config.LLM_MODEL.strip() if (config.LLM_MODEL and config.LLM_MODEL.strip()) else None
    return key_ok, model
