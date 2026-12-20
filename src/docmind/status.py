"""Shared read-only status checks for the vector index, library, and LLM config."""

import json
from pathlib import Path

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


def library_summary(index_dir: str | Path | None = None) -> list[dict]:
    """Summarize indexed reports (name, company, page count, chunk count) from chunks.json only."""
    target_dir = Path(index_dir) if index_dir is not None else config.INDEX_DIR
    chunks_path = target_dir / "chunks.json"
    if not chunks_path.exists():
        return []

    try:
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    if not isinstance(chunks, list):
        return []

    stats_by_doc: dict[str, dict] = {}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        doc = chunk.get("doc")
        if not doc:
            continue
        entry = stats_by_doc.setdefault(doc, {"pages": set(), "n_chunks": 0})
        entry["n_chunks"] += 1
        page = chunk.get("page")
        if page is not None:
            entry["pages"].add(page)

    summary: list[dict] = []
    for doc in sorted(stats_by_doc):
        entry = stats_by_doc[doc]
        stem = Path(doc).stem
        first_word = stem.split()[0].upper() if stem.split() else ""
        display_name = doc[:-4] if doc.lower().endswith(".pdf") else doc
        summary.append(
            {
                "doc": doc,
                "name": display_name,
                "company": config.company_label(doc),
                "company_key": first_word,
                "n_pages": len(entry["pages"]),
                "n_chunks": entry["n_chunks"],
            }
        )
    return summary
