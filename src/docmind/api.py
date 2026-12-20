"""FastAPI HTTP service exposing GET /health and POST /query for DocMind."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import threading
from typing import Any, Callable
from uuid import uuid4

from fastapi import Depends, FastAPI, Response
from fastapi.responses import JSONResponse
from google.genai import errors
import httpx
import httpx2
from pydantic import BaseModel, Field, field_validator

from docmind import config, embeddings, generate, pipeline, retrieval, store

logger = logging.getLogger("docmind.api")
_LOG_LOCK = threading.Lock()


class QueryRequest(BaseModel):
    """Incoming question payload validated against length and top-k bounds."""

    question: str
    k: int = Field(default_factory=lambda: config.TOP_K, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 3 or len(stripped) > config.MAX_QUESTION_CHARS:
            raise ValueError(
                f"question must be between 3 and {config.MAX_QUESTION_CHARS} characters after stripping."
            )
        return stripped


class ChunkOut(BaseModel):
    """Serializable representation of a cited or retrieved document chunk."""

    doc: str
    page: int
    chunk_id: str
    score: float
    text: str


class LatencyOut(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    retrieval: float
    llm: float
    total: float


class QueryResponse(BaseModel):
    """Grounded QA response with request ID, cited sources, and retrieved context."""

    request_id: str
    question: str
    answer: str
    refused: bool
    uncited: bool
    sources: list[ChunkOut]
    retrieved: list[ChunkOut]
    retrieval_mode: str
    latency_ms: LatencyOut


class HealthResponse(BaseModel):
    """Cheap readiness report checking index files and key presence without loading models."""

    status: str
    index_ready: bool
    n_chunks: int | None
    index_built_at: str | None
    retrieval_mode: str
    embedding_model: str
    llm_model: str | None
    llm_key_configured: bool


def get_answer_fn() -> Callable[..., dict]:
    """Dependency returning the QA pipeline function (overrideable in tests)."""
    return pipeline.answer_question


def _warm_up() -> None:
    """Preload index, BM25 (if hybrid), and embedding model at startup without calling LLM."""
    try:
        store.load_index()
        embeddings.load_model()
        if config.RETRIEVAL_MODE == "hybrid":
            retrieval.get_search_fn("hybrid")
        logger.info("Startup warmup complete (retrieval_mode=%s).", config.RETRIEVAL_MODE)
    except (FileNotFoundError, ValueError) as exc:
        # Keep the server alive so /health reports index_ready=false cleanly.
        logger.warning("Index warmup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Run non-LLM index/model warmup when the FastAPI app starts."""
    _warm_up()
    yield


app = FastAPI(title="DocMind API", lifespan=lifespan)


def _check_index_health() -> tuple[bool, int | None, str | None]:
    """Check whether index.faiss, chunks.json, and matching meta.json exist on disk."""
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


def _is_llm_configured() -> tuple[bool, str | None]:
    """Return whether LLM_API_KEY is valid (never the key itself) and configured LLM_MODEL."""
    try:
        config.require_api_key()
        key_ok = True
    except RuntimeError:
        key_ok = False
    model = config.LLM_MODEL.strip() if (config.LLM_MODEL and config.LLM_MODEL.strip()) else None
    return key_ok, model


def _write_query_log(entry: dict[str, Any]) -> None:
    """Append one JSONL record to LOG_DIR/queries.jsonl without ever failing the request."""
    try:
        log_dir = config.LOG_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "queries.jsonl"
        line = json.dumps(entry, ensure_ascii=False)
        with _LOG_LOCK:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except Exception as exc:
        logger.warning("Failed to append query log (request_id=%s): %s", entry.get("request_id"), exc)


def _error_response(
    status_code: int,
    detail: str,
    request_id: str,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    headers = {"X-Request-ID": request_id, **(extra_headers or {})}
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail, "request_id": request_id},
        headers=headers,
    )


def _classify_error(exc: Exception) -> tuple[int, str, dict[str, str]]:
    """Map internal/upstream exceptions to safe HTTP status codes, messages, and headers."""
    msg = str(exc)

    if isinstance(exc, FileNotFoundError) or (
        isinstance(exc, ValueError)
        and ("Embedding model mismatch" in msg or "Index/chunk count mismatch" in msg)
    ):
        return 503, "Index not ready. Run python -m docmind.store first.", {}

    if isinstance(exc, RuntimeError) and (
        msg.startswith("LLM_API_KEY is not set") or msg.startswith("LLM_MODEL is not set")
    ):
        return 503, msg, {}

    if isinstance(exc, generate.QuotaExceededError):
        headers: dict[str, str] = {}
        if exc.retry_delay_seconds is not None:
            capped = min(max(0, int(round(exc.retry_delay_seconds))), 3600)
            headers["Retry-After"] = str(capped)
        return (
            429,
            "The AI service quota is used up (daily or per minute). Try again later.",
            headers,
        )

    if generate._is_timeout_error(exc) or (
        exc.__cause__ is not None and generate._is_timeout_error(exc.__cause__)
    ):
        return 504, "The AI service took too long.", {}

    is_upstream_llm_or_network = isinstance(
        exc, (errors.APIError, httpx.HTTPError, httpx2.HTTPError, ConnectionError)
    ) or (
        isinstance(exc, RuntimeError)
        and (
            msg.startswith("Gemini ")
            or msg.startswith("Invalid LLM_MODEL")
            or isinstance(
                exc.__cause__,
                (errors.APIError, httpx.HTTPError, httpx2.HTTPError, OSError),
            )
        )
    )
    if is_upstream_llm_or_network:
        return 502, "The AI service returned an error.", {}

    return 500, "Internal error", {}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report index readiness and non-secret config status without loading heavy models."""
    index_ready, n_chunks, index_built_at = _check_index_health()
    key_ok, llm_model = _is_llm_configured()
    return HealthResponse(
        status="ok" if index_ready else "degraded",
        index_ready=index_ready,
        n_chunks=n_chunks,
        index_built_at=index_built_at,
        retrieval_mode=config.RETRIEVAL_MODE,
        embedding_model=config.EMBEDDING_MODEL,
        llm_model=llm_model,
        llm_key_configured=key_ok,
    )


@app.post("/query", response_model=QueryResponse)
def query(
    req: QueryRequest,
    response: Response,
    answer_fn: Callable[..., dict] = Depends(get_answer_fn),
) -> QueryResponse | JSONResponse:
    """Answer a question via the RAG pipeline, map errors safely, and log non-secret metadata."""
    request_id = uuid4().hex
    status_code = 200
    error_type: str | None = None
    result: dict[str, Any] | None = None

    try:
        result = answer_fn(req.question, k=req.k)
        response.headers["X-Request-ID"] = request_id
        return QueryResponse(
            request_id=request_id,
            question=result["question"],
            answer=result["answer"],
            refused=result["refused"],
            uncited=result["uncited"],
            sources=[ChunkOut(**s) for s in result["sources"]],
            retrieved=[ChunkOut(**c) for c in result["retrieved"]],
            retrieval_mode=result["retrieval_mode"],
            latency_ms=LatencyOut(**result["latency_ms"]),
        )
    except Exception as exc:
        error_type = type(exc).__name__
        status_code, detail, extra_headers = _classify_error(exc)
        if status_code >= 500:
            logger.exception("Query failed (request_id=%s, status=%s)", request_id, status_code)
        else:
            logger.warning("Query rejected (request_id=%s, status=%s): %s", request_id, status_code, exc)
        return _error_response(status_code, detail, request_id, extra_headers=extra_headers)
    finally:
        # Never write answer text or secrets to the JSONL query log.
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "question": req.question,
            "k": req.k,
            "retrieval_mode": (
                result.get("retrieval_mode", config.RETRIEVAL_MODE)
                if result is not None
                else config.RETRIEVAL_MODE
            ),
            "retrieved_chunk_ids": (
                result.get("retrieved_chunk_ids", [])
                if result is not None
                else []
            ),
            "refused": bool(result["refused"]) if result is not None else None,
            "uncited": bool(result["uncited"]) if result is not None else None,
            "latency_ms": result.get("latency_ms") if result is not None else None,
            "status_code": status_code,
            "error_type": error_type,
        }
        _write_query_log(log_entry)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
