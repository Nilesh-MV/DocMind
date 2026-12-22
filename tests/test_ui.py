"""Offline unit tests for UI helpers, shared status checks, and Streamlit AppTest."""

import json
from pathlib import Path

from google.genai import errors
import httpx2
import pytest
from streamlit.testing.v1 import AppTest

from docmind import config, embeddings, generate, pipeline, retrieval, status, ui_helpers


def test_friendly_error_maps_all_cases_without_leaks() -> None:
    fake_secret = "FAKE-KEY-123"
    fake_path = "/Users/secret/private/report.pdf"
    raw_msg = f"RAW UPSTREAM TRACEBACK {fake_secret} {fake_path}"

    cases = [
        (generate.QuotaExceededError(raw_msg, retry_delay_seconds=45.0, is_daily=False), "AI quota exceeded", 45),
        (generate.QuotaExceededError(raw_msg, retry_delay_seconds=None, is_daily=True), "AI quota exceeded", None),
        (RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in."), "API key missing", None),
        (RuntimeError("LLM_MODEL is not set. Add LLM_MODEL to your .env file."), "Model not configured", None),
        (FileNotFoundError(f"Missing {fake_path} {fake_secret}"), "Index not ready", None),
        (ValueError(f"Embedding model mismatch {fake_path}"), "Index not ready", None),
        (httpx2.ReadTimeout(raw_msg), "Request timed out", None),
        (TimeoutError(raw_msg), "Request timed out", None),
        (ConnectionError(raw_msg), "AI service error", None),
        (errors.ServerError(502, {"error": {"message": raw_msg}}), "AI service error", None),
        (KeyError(raw_msg), "Unexpected error", None),
    ]

    for exc, expected_title, expected_retry in cases:
        title, message, retry_s = ui_helpers.friendly_error(exc)
        assert title == expected_title
        assert retry_s == expected_retry
        combined = f"{title} {message}"
        assert fake_secret not in combined
        assert fake_path not in combined
        assert "RAW UPSTREAM" not in combined
        assert "Traceback" not in combined


def test_ui_formatting_state_samples_and_session_limit() -> None:
    assert (
        ui_helpers.format_source_label({"doc": "DMART Annual Report 2026.pdf", "page": 5})
        == "DMART Annual Report 2026.pdf, PDF page 5"
    )
    assert ui_helpers.answer_state({"refused": True, "uncited": False}) == "refused"
    assert ui_helpers.answer_state({"refused": False, "uncited": True}) == "uncited"
    assert ui_helpers.answer_state({"refused": False, "uncited": False}) == "ok"

    assert len(ui_helpers.SAMPLE_QUESTIONS) == 4
    assert "What is the CEO's favourite colour?" in ui_helpers.SAMPLE_QUESTIONS

    assert ui_helpers.session_limit_reached(0) is False
    assert ui_helpers.session_limit_reached(19) is False
    assert ui_helpers.session_limit_reached(20) is True
    assert ui_helpers.session_limit_reached(5, max_per_session=5) is True

    refused_notice = ui_helpers.format_refused_notice()
    assert "No answer found in the passages I retrieved" in refused_notice
    assert (
        "The reports may not contain this, or my search may have missed it. "
        "Try naming the company (DMart, Nykaa or Trent), rephrasing the question, "
        "or check the PDF."
    ) in refused_notice


def test_status_helpers_with_tmp_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "LLM_API_KEY", "FAKE-KEY-123")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")

    ready, n_chunks, built_at = status.index_status()
    assert (ready, n_chunks, built_at) == (False, None, None)

    key_ok, model = status.llm_status()
    assert key_ok is True
    assert model == "gemini-4-hydrogen"

    config.INDEX_DIR.mkdir(parents=True)
    (config.INDEX_DIR / "index.faiss").write_bytes(b"fake")
    (config.INDEX_DIR / "chunks.json").write_text("[]", encoding="utf-8")
    (config.INDEX_DIR / "meta.json").write_text(
        json.dumps(
            {
                "embedding_model": config.EMBEDDING_MODEL,
                "chunk_count": 123,
                "created_at": "2026-12-20T10:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    ready, n_chunks, built_at = status.index_status()
    assert ready is True
    assert n_chunks == 123
    assert built_at == "2026-12-20T10:00:00+00:00"


def test_streamlit_app_smoke_with_fakes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "LLM_API_KEY", "FAKE-KEY-123")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")

    config.INDEX_DIR.mkdir(parents=True)
    (config.INDEX_DIR / "index.faiss").write_bytes(b"fake")
    (config.INDEX_DIR / "chunks.json").write_text("[]", encoding="utf-8")
    (config.INDEX_DIR / "meta.json").write_text(
        json.dumps(
            {
                "embedding_model": config.EMBEDDING_MODEL,
                "chunk_count": 10,
                "created_at": "2026-12-20T10:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    fake_chunk = {
        "doc": "DMART Annual Report 2026.pdf",
        "page": 5,
        "chunk_id": "DMART::p5::c0",
        "score": 0.9,
        "rank": 1,
        "text": "DMart operated 500 stores across India.",
    }

    warmup_queries: list[str] = []
    monkeypatch.setattr(retrieval, "get_search_fn", lambda mode=None: (lambda q, k=5: [fake_chunk]))
    monkeypatch.setattr(
        embeddings,
        "embed_query",
        lambda text: warmup_queries.append(text) or [[0.0, 0.0, 0.0, 0.0]],
    )
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda question, k=5: {
            "question": question,
            "answer": "DMart operates 500 stores [1].",
            "refused": False,
            "uncited": False,
            "sources": [fake_chunk],
            "retrieved": [fake_chunk],
            "retrieved_chunk_ids": ["DMART::p5::c0"],
            "retrieval_mode": "hybrid",
            "latency_ms": {"retrieval": 10.0, "llm": 120.0, "total": 130.0},
        },
    )

    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
    app_path = config.PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=10)
    assert not at.exception
    assert warmup_queries == ["warmup"]
    assert any(
        "Tip: name the company" in cap.value
        for cap in at.caption
    )

    at.chat_input[0].set_value("How many stores does DMart operate?").run(timeout=10)
    assert not at.exception

    md_texts = [elem.value for elem in at.markdown]
    assert any("DMart operates 500 stores [1]." in text for text in md_texts)
    assert any("Answered with sources" in text for text in md_texts)

    expander_labels = [exp.label for exp in at.expander]
    caption_texts = [str(cap.value) for cap in at.caption]
    assert any("Show passage" in label for label in expander_labels)
    assert any("DMART Annual Report 2026.pdf, PDF page 5" in text for text in caption_texts)
    # Ensure the fake key never renders in any visible element.
    rendered_text = " ".join(
        [str(e.value) for e in at.markdown]
        + [str(e.value) for e in at.text]
        + caption_texts
        + [str(e.value) for e in at.sidebar.markdown]
    )
    assert "FAKE-KEY-123" not in rendered_text


def test_streamlit_app_refused_state_shows_helpful_info_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "LLM_API_KEY", "FAKE-KEY-123")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    config.INDEX_DIR.mkdir(parents=True)
    (config.INDEX_DIR / "index.faiss").write_bytes(b"fake")
    (config.INDEX_DIR / "chunks.json").write_text("[]", encoding="utf-8")
    (config.INDEX_DIR / "meta.json").write_text(
        json.dumps(
            {
                "embedding_model": config.EMBEDDING_MODEL,
                "chunk_count": 10,
                "created_at": "2026-12-20T10:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(retrieval, "get_search_fn", lambda mode=None: (lambda q, k=5: []))
    monkeypatch.setattr(embeddings, "embed_query", lambda text: [[0.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda question, k=5: {
            "question": question,
            "answer": generate.REFUSAL_TEXT,
            "refused": True,
            "uncited": False,
            "sources": [],
            "retrieved": [],
            "retrieved_chunk_ids": [],
            "retrieval_mode": "hybrid",
            "latency_ms": {"retrieval": 5.0, "llm": 50.0, "total": 55.0},
        },
    )

    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
    app_path = config.PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=10)

    at.chat_input[0].set_value("What is the CEO's favourite colour?").run(timeout=10)
    assert not at.exception

    md_texts = [elem.value for elem in at.markdown]
    info_texts = [elem.value for elem in at.info]
    assert any("No answer found in the passages I retrieved" in text for text in md_texts)
    assert any("Try naming the company (DMart, Nykaa or Trent)" in text for text in info_texts)
    assert len(at.error) == 0
