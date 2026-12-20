"""Pure UI formatting, validation, sanitization, and palette helpers (no Streamlit imports)."""

from pathlib import Path
import re

from google.genai import errors
import httpx
import httpx2

from docmind import generate

PALETTE: dict[str, str] = {
    "background": "#0B0F1A",
    "surface": "#111827",
    "surface_2": "#182036",
    "border": "#263049",
    "text": "#E8ECF6",
    "muted": "#9AA3BC",
    "accent_start": "#6366F1",
    "accent_end": "#22D3EE",
    "success": "#34D399",
    "info": "#60A5FA",
    "warning": "#FBBF24",
    "error": "#F87171",
    "dmart": "#2DD4BF",
    "nykaa": "#F472B6",
    "trent": "#C084FC",
}

COMPANY_DOTS: dict[str, tuple[str, str]] = {
    "DMART": ("DMart", PALETTE["dmart"]),
    "NYKAA": ("Nykaa", PALETTE["nykaa"]),
    "TRENT": ("Trent", PALETTE["trent"]),
}

SAMPLE_QUESTIONS: list[str] = [
    "How many stores does DMart operate?",
    "What was Trent's standalone total income for FY26?",
    "Who is the Chief Financial Officer of Nykaa?",
    "What is the CEO's favourite colour?",
]

SAMPLE_QUESTIONS_META: list[dict[str, str]] = [
    {"question": SAMPLE_QUESTIONS[0], "label": "Count"},
    {"question": SAMPLE_QUESTIONS[1], "label": "Table number"},
    {"question": SAMPLE_QUESTIONS[2], "label": "Name"},
    {"question": SAMPLE_QUESTIONS[3], "label": "Should be refused"},
]

# from eval/results/20261219-173926 graded run, update after any re-evaluation
EVAL_SUMMARY: dict[str, object] = {
    "total": 30,
    "correct": 25,
    "partial": 2,
    "wrong": 3,
    "hallucinated": 0,
    "text": (
        "On my 30 test questions: 25 correct, 2 partly correct, "
        "3 wrong, none invented. Numbers in tables are the weak spot."
    ),
}

REFUSED_TITLE = "No answer found in the passages I retrieved"
REFUSED_BODY = (
    "The reports may not contain this, or my search may have missed it. "
    "Try naming the company (DMart, Nykaa or Trent), rephrasing the question, "
    "or check the PDF."
)

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def sanitize_answer(text: str) -> str:
    """Remove markdown images, flatten [text](url) links to text, and escape < and >."""
    cleaned = _MD_IMAGE_RE.sub("", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    return cleaned.replace("<", "&lt;").replace(">", "&gt;")


def citation_numbers(result: dict) -> dict[str, int]:
    """Return {chunk_id: n} mapping each retrieved chunk to its 1-based [n] position."""
    mapping: dict[str, int] = {}
    for idx, chunk in enumerate(result.get("retrieved") or [], start=1):
        cid = chunk.get("chunk_id")
        if cid and cid not in mapping:
            mapping[cid] = idx
    return mapping


def company_dot_info(doc: str) -> tuple[str, str]:
    """Return (short_name, hex_color) strictly from the fixed company allowlist."""
    stem = Path(doc).stem
    first_word = stem.split()[0].upper() if stem.split() else ""
    return COMPANY_DOTS.get(first_word, ("Report", PALETTE["muted"]))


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
