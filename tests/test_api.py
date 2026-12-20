"""Offline unit tests for the FastAPI /health and /query endpoints."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx2
import pytest

from docmind import api, config, generate


@pytest.fixture(autouse=True)
def _isolate_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point index/log paths to tmp_path and set a fake key for leak checks."""
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(config, "LLM_API_KEY", "FAKE-KEY-123")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    try:
        yield
    finally:
        api.app.dependency_overrides.clear()


def _fake_result(question: str, k: int = 5) -> dict:
    chunk_1 = {
        "doc": "TRENT Annual Report 2026.pdf",
        "page": 127,
        "chunk_id": "TRENT::p127::c4",
        "score": 0.91,
        "text": "Standalone total income was ₹20,075.87 crore in FY26.",
    }
    chunk_2 = {
        "doc": "TRENT Annual Report 2026.pdf",
        "page": 128,
        "chunk_id": "TRENT::p128::c0",
        "score": 0.72,
        "text": "Additional notes.",
    }
    retrieved = [chunk_1, chunk_2][:k]
    return {
        "question": question,
        "answer": "Trent's standalone total income was ₹20,075.87 crore [1].",
        "refused": False,
        "uncited": False,
        "sources": [chunk_1],
        "retrieved": retrieved,
        "retrieved_chunk_ids": [c["chunk_id"] for c in retrieved],
        "retrieval_mode": "hybrid",
        "latency_ms": {"retrieval": 12.3, "llm": 345.6, "total": 357.9},
    }


def test_health_missing_and_ready_index() -> None:
    client = TestClient(api.app)

    # Missing index still returns 200 with index_ready=False and never leaks the API key.
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "FAKE-KEY-123" not in resp.text
    body = resp.json()
    assert body["index_ready"] is False
    assert body["n_chunks"] is None
    assert body["index_built_at"] is None
    assert body["embedding_model"] == config.EMBEDDING_MODEL
    assert body["llm_model"] == "gemini-4-hydrogen"
    assert body["llm_key_configured"] is True

    # Create fake ready index files under tmp_path / "index".
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (config.INDEX_DIR / "index.faiss").write_bytes(b"fake")
    (config.INDEX_DIR / "chunks.json").write_text("[]", encoding="utf-8")
    (config.INDEX_DIR / "meta.json").write_text(
        json.dumps(
            {
                "embedding_model": config.EMBEDDING_MODEL,
                "chunk_count": 42,
                "created_at": "2026-12-20T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    resp_ready = client.get("/health")
    assert resp_ready.status_code == 200
    assert "FAKE-KEY-123" not in resp_ready.text
    ready_body = resp_ready.json()
    assert ready_body["index_ready"] is True
    assert ready_body["n_chunks"] == 42
    assert ready_body["index_built_at"] == "2026-12-20T00:00:00+00:00"
    assert ready_body["retrieval_mode"] == config.RETRIEVAL_MODE


def test_query_validation_errors_return_422(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MAX_QUESTION_CHARS", 20)
    client = TestClient(api.app)

    invalid_payloads = [
        {"question": ""},
        {"question": "  ab  "},
        {"question": "x" * 21},
        {"question": "Valid question?", "k": 0},
        {"question": "Valid question?", "k": 11},
    ]
    for payload in invalid_payloads:
        resp = client.post("/query", json=payload)
        assert resp.status_code == 422, f"Expected 422 for {payload}, got {resp.status_code}"


def test_query_success_returns_expected_fields_header_and_safe_log() -> None:
    api.app.dependency_overrides[api.get_answer_fn] = lambda: _fake_result
    client = TestClient(api.app)

    resp = client.post("/query", json={"question": "  What was Trent income?  ", "k": 2})
    assert resp.status_code == 200
    assert "FAKE-KEY-123" not in resp.text

    req_id = resp.headers.get("X-Request-ID")
    assert req_id
    data = resp.json()
    assert data["request_id"] == req_id
    assert data["question"] == "What was Trent income?"
    assert "20,075.87" in data["answer"]
    assert data["refused"] is False
    assert data["uncited"] is False
    assert data["retrieval_mode"] == "hybrid"
    assert set(data["latency_ms"].keys()) == {"retrieval", "llm", "total"}
    assert len(data["sources"]) == 1
    assert len(data["retrieved"]) == 2
    for chunk in data["sources"] + data["retrieved"]:
        assert {"doc", "page", "chunk_id", "score", "text"}.issubset(chunk.keys())

    # Verify JSONL query log entry has required metadata and excludes answer text & API key.
    log_path = config.LOG_DIR / "queries.jsonl"
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "FAKE-KEY-123" not in lines[0]
    assert "20,075.87" not in lines[0]
    record = json.loads(lines[0])
    assert record["request_id"] == req_id
    assert record["question"] == "What was Trent income?"
    assert record["k"] == 2
    assert record["retrieval_mode"] == "hybrid"
    assert record["retrieved_chunk_ids"] == ["TRENT::p127::c4", "TRENT::p128::c0"]
    assert record["refused"] is False
    assert record["uncited"] is False
    assert record["status_code"] == 200
    assert record["error_type"] is None
    assert "answer" not in record


def test_query_error_mapping_and_no_secret_or_raw_error_leak() -> None:
    client = TestClient(api.app)

    def _raise(exc: Exception):
        def _fn(question: str, k: int = 5) -> dict:
            raise exc
        return _fn

    # 1. Index missing -> 503
    api.app.dependency_overrides[api.get_answer_fn] = lambda: _raise(
        FileNotFoundError("Missing index")
    )
    r503_idx = client.post("/query", json={"question": "Any question?"})
    assert r503_idx.status_code == 503
    assert "Index not ready" in r503_idx.json()["detail"]
    assert r503_idx.json()["request_id"] == r503_idx.headers["X-Request-ID"]

    # 2. Missing key -> 503
    api.app.dependency_overrides[api.get_answer_fn] = lambda: _raise(
        RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    )
    r503_key = client.post("/query", json={"question": "Any question?"})
    assert r503_key.status_code == 503
    assert "LLM_API_KEY is not set" in r503_key.json()["detail"]

    # 3. Quota exceeded -> 429 with capped Retry-After header
    api.app.dependency_overrides[api.get_answer_fn] = lambda: _raise(
        generate.QuotaExceededError("Daily quota raw details", retry_delay_seconds=72923.0, is_daily=True)
    )
    r429 = client.post("/query", json={"question": "Any question?"})
    assert r429.status_code == 429
    assert r429.headers.get("Retry-After") == "3600"
    assert "quota" in r429.json()["detail"].lower()

    # 4. Timeout -> 504
    api.app.dependency_overrides[api.get_answer_fn] = lambda: _raise(
        httpx2.ReadTimeout("upstream socket timed out")
    )
    r504 = client.post("/query", json={"question": "Any question?"})
    assert r504.status_code == 504
    assert r504.json()["detail"] == "The AI service took too long."

    # 5. Other upstream LLM/network error -> 502 without raw error text or key
    api.app.dependency_overrides[api.get_answer_fn] = lambda: _raise(
        ConnectionError("RAW UPSTREAM STACK TRACE FAKE-KEY-123")
    )
    r502 = client.post("/query", json={"question": "Any question?"})
    assert r502.status_code == 502
    assert r502.json()["detail"] == "The AI service returned an error."
    assert "RAW UPSTREAM" not in r502.text
    assert "FAKE-KEY-123" not in r502.text

    # 6. Unexpected bug -> 500
    api.app.dependency_overrides[api.get_answer_fn] = lambda: _raise(KeyError("secret_bug"))
    r500 = client.post("/query", json={"question": "Any question?"})
    assert r500.status_code == 500
    assert r500.json()["detail"] == "Internal error"
    assert "secret_bug" not in r500.text

    # All 6 failed calls should also have written sanitized JSON lines.
    log_lines = (config.LOG_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 6
    assert all("FAKE-KEY-123" not in line and "RAW UPSTREAM" not in line for line in log_lines)


def test_logging_failure_does_not_break_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Make LOG_DIR point to an existing file so mkdir/open fails inside _write_query_log.
    blocking_file = tmp_path / "not_a_directory"
    blocking_file.write_text("occupied", encoding="utf-8")
    monkeypatch.setattr(config, "LOG_DIR", blocking_file)

    api.app.dependency_overrides[api.get_answer_fn] = lambda: _fake_result
    client = TestClient(api.app)

    resp = client.post("/query", json={"question": "What was Trent income?"})
    assert resp.status_code == 200
    assert "20,075.87" in resp.json()["answer"]


def test_lifespan_missing_index_warns_and_keeps_running() -> None:
    with TestClient(api.app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["index_ready"] is False
