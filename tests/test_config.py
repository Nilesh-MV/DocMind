"""Smoke tests for docmind configuration."""

import importlib

import pytest

from docmind import config


def test_config_values_and_pdf_dir() -> None:
    # Overlap must be strictly smaller than chunk size so a sliding window advances.
    assert config.CHUNK_OVERLAP < config.CHUNK_SIZE
    # Verify path resolution points to the real data/pdfs directory on disk.
    assert config.PDF_DIR.exists()


def test_require_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing, empty, or placeholder keys must raise a clear error before LLM calls.
    for invalid in (None, "", "your_api_key_here"):
        monkeypatch.setattr(config, "LLM_API_KEY", invalid)
        with pytest.raises(RuntimeError, match="LLM_API_KEY is not set"):
            config.require_api_key()

    # Once a real key is configured, require_api_key() returns it unchanged.
    monkeypatch.setattr(config, "LLM_API_KEY", "test-secret-key")
    assert config.require_api_key() == "test-secret-key"


def test_require_llm_model(monkeypatch: pytest.MonkeyPatch) -> None:
    for invalid in (None, "", "   "):
        monkeypatch.setattr(config, "LLM_MODEL", invalid)
        with pytest.raises(RuntimeError, match="LLM_MODEL is not set"):
            config.require_llm_model()

    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    assert config.require_llm_model() == "gemini-4-hydrogen"


def test_retrieval_mode_validation() -> None:
    assert config.validate_retrieval_mode("dense") == "dense"
    assert config.validate_retrieval_mode("HYBRID") == "hybrid"

    for invalid in ("", "bm25", "semantic", None):
        with pytest.raises(ValueError, match="dense.*hybrid"):
            config.validate_retrieval_mode(invalid)


def test_retrieval_mode_default_is_hybrid_and_dense_override_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        assert config.RETRIEVAL_MODE == "hybrid"

        monkeypatch.setenv("RETRIEVAL_MODE", "dense")
        importlib.reload(config)
        assert config.RETRIEVAL_MODE == "dense"
    finally:
        monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
        importlib.reload(config)
