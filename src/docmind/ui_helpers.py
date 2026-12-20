"""Pure UI formatting, validation, and error-mapping helpers (no Streamlit imports)."""

from google.genai import errors
import httpx
import httpx2

from docmind import generate

SAMPLE_QUESTIONS: list[str] = [
    "How many stores does DMart operate?",
    "What was Trent's standalone total income for FY26?",
    "Who is the Chief Financial Officer of Nykaa?",
    "What is the CEO's favourite colour?",
]

REFUSED_TITLE = "No answer found in the passages I retrieved"
REFUSED_BODY = (
    "The reports may not contain this, or my search may have missed it. "
    "Try naming the company (DMart, Nykaa or Trent), rephrasing the question, "
    "or check the PDF."
)


def format_refused_notice() -> str:
    """Format the helpful non-error info notice shown when the answer is refused."""
    return f"**{REFUSED_TITLE}**\n\n{REFUSED_BODY}"


def friendly_error(exc: Exception) -> tuple[str, str, int | None]:
    """Map exceptions to safe (title, message, retry_seconds) without leaking keys or paths."""
    msg = str(exc)

    if isinstance(exc, FileNotFoundError) or (
        isinstance(exc, ValueError)
        and ("Embedding model mismatch" in msg or "Index/chunk count mismatch" in msg)
    ):
        return (
            "Index not ready",
            "The document index is not built or does not match the configured model. Run python -m docmind.store first.",
            None,
        )

    if isinstance(exc, RuntimeError):
        if msg.startswith("LLM_API_KEY is not set"):
            return (
                "API key missing",
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it in.",
                None,
            )
        if msg.startswith("LLM_MODEL is not set"):
            return (
                "Model not configured",
                "LLM_MODEL is not set. Add LLM_MODEL to your .env file.",
                None,
            )

    if isinstance(exc, generate.QuotaExceededError):
        retry_seconds = (
            max(0, int(round(exc.retry_delay_seconds)))
            if exc.retry_delay_seconds is not None
            else None
        )
        return (
            "AI quota exceeded",
            "The AI service quota is used up (daily or per minute). Try again later.",
            retry_seconds,
        )

    if generate._is_timeout_error(exc) or (
        exc.__cause__ is not None and generate._is_timeout_error(exc.__cause__)
    ):
        return (
            "Request timed out",
            "The AI service took too long to respond. Please try again.",
            None,
        )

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
        return (
            "AI service error",
            "The AI service returned an error. Please try again later.",
            None,
        )

    return (
        "Unexpected error",
        "Something went wrong while answering your question. Please try again.",
        None,
    )


def format_source_label(chunk: dict) -> str:
    """Format a retrieved or cited chunk as '<doc>, PDF page <page>'."""
    doc = chunk.get("doc", "Unknown document")
    page = chunk.get("page", "?")
    return f"{doc}, PDF page {page}"


def answer_state(result: dict) -> str:
    """Classify a pipeline result dict as 'refused', 'uncited', or 'ok'."""
    if result.get("refused"):
        return "refused"
    if result.get("uncited"):
        return "uncited"
    return "ok"


def session_limit_reached(count: int, max_per_session: int = 20) -> bool:
    """Return True once the browser session reaches its maximum question count."""
    return count >= max_per_session
