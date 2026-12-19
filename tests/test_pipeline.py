"""Unit tests for the end-to-end RAG pipeline with fake search and LLM."""

import pytest

from docmind import config, generate, pipeline


def _fake_chunks() -> list[dict]:
    return [
        {
            "doc": "DMART Annual Report 2026.pdf",
            "page": 5,
            "chunk_id": "DMART::p5::c0",
            "score": 0.81,
            "rank": 1,
            "text": "DMart operated 415 stores.",
        },
        {
            "doc": "NYKAA Annual Report 2026.pdf",
            "page": 17,
            "chunk_id": "NYKAA::p17::c0",
            "score": 0.74,
            "rank": 2,
            "text": "GMV grew 28% YoY to ₹19,963 crores.",
        },
        {
            "doc": "TRENT Annual Report 2026.pdf",
            "page": 127,
            "chunk_id": "TRENT::p127::c4",
            "score": 0.72,
            "rank": 3,
            "text": "Standalone Total Income was 20,075.87.",
        },
    ]


def test_pipeline_maps_valid_citations_and_ignores_out_of_range() -> None:
    chunks = _fake_chunks()

    result = pipeline.answer_question(
        "Summarize stores and income",
        k=3,
        search_fn=lambda q, k: chunks[:k],
        llm_fn=lambda prompt: "DMart had 415 stores [1] and Trent income was 20,075.87 [3][9].",
    )

    assert result["refused"] is False
    assert result["uncited"] is False
    assert [s["chunk_id"] for s in result["sources"]] == [
        "DMART::p5::c0",
        "TRENT::p127::c4",
    ]
    assert len(result["retrieved"]) == 3
    assert set(result["latency_ms"].keys()) == {"retrieval", "llm", "total"}


def test_pipeline_detects_refusal() -> None:
    chunks = _fake_chunks()

    result = pipeline.answer_question(
        "What is the CEO's favourite colour?",
        k=3,
        search_fn=lambda q, k: chunks[:k],
        llm_fn=lambda prompt: generate.REFUSAL_TEXT,
    )

    assert result["refused"] is True
    assert result["uncited"] is False
    assert result["sources"] == []


def test_pipeline_flags_uncited_when_not_refused_and_no_valid_citation() -> None:
    chunks = _fake_chunks()

    result = pipeline.answer_question(
        "How many stores?",
        k=3,
        search_fn=lambda q, k: chunks[:k],
        llm_fn=lambda prompt: "There are 415 stores [9].",
    )

    assert result["refused"] is False
    assert result["uncited"] is True
    assert result["sources"] == []
    assert result["retrieved_chunk_ids"] == ["DMART::p5::c0", "NYKAA::p17::c0", "TRENT::p127::c4"]


def test_answer_question_uses_get_search_fn_and_includes_retrieval_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = _fake_chunks()[:2]
    requested_modes: list[str] = []

    def fake_get_search_fn(mode: str | None = None):
        requested_modes.append(str(mode))
        return lambda q, k=5: chunks[:k]

    monkeypatch.setattr(config, "RETRIEVAL_MODE", "hybrid")
    monkeypatch.setattr(pipeline, "get_search_fn", fake_get_search_fn)

    result = pipeline.answer_question(
        "What is Nykaa's GMV?",
        k=2,
        llm_fn=lambda prompt: "GMV grew 28% YoY [2].",
    )

    assert requested_modes == ["hybrid"]
    assert result["retrieval_mode"] == "hybrid"
    assert result["retrieved_chunk_ids"] == ["DMART::p5::c0", "NYKAA::p17::c0"]
    assert [s["chunk_id"] for s in result["sources"]] == ["NYKAA::p17::c0"]
