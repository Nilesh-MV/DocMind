"""Pure UI formatting, validation, sanitization, and theme palette helpers."""

from pathlib import Path
import re

from google.genai import errors
import httpx
import httpx2

from docmind import generate

PALETTES: dict[str, dict[str, str]] = {
    "dark": {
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
    },
    "light": {
        "background": "#F6F7FB",
        "surface": "#FFFFFF",
        "surface_2": "#EEF1F8",
        "border": "#B8C1D9",
        "border_strong": "#9AA5C4",
        "text": "#141A2E",
        "muted": "#5B6480",
        "accent_start": "#4F46E5",
        "accent_end": "#0E7490",
        "success": "#047857",
        "info": "#1D4ED8",
        "warning": "#92400E",
        "error": "#B91C1C",
        "dmart": "#0F9488",
        "nykaa": "#DB2777",
        "trent": "#7C3AED",
    },
}

# Backwards-compatible alias pointing to the default dark palette.
PALETTE: dict[str, str] = PALETTES["dark"]

COMPANY_NAMES: dict[str, str] = {
    "DMART": "DMart",
    "NYKAA": "Nykaa",
    "TRENT": "Trent",
}

SAMPLE_QUESTIONS: list[str] = [
    "How many stores does DMart operate?",
    "What was Trent's standalone total income for FY26?",
    "Who is the Chief Financial Officer of Nykaa?",
    "What is the CEO's favourite colour?",
]

SAMPLE_GROUPS: tuple[str, ...] = ("Numbers", "Names and dates", "Not in the reports")

SAMPLE_QUESTIONS_META: list[dict[str, str]] = [
    {"question": SAMPLE_QUESTIONS[0], "label": "Count", "group": "Numbers"},
    {"question": SAMPLE_QUESTIONS[1], "label": "Table number", "group": "Numbers"},
    {"question": SAMPLE_QUESTIONS[2], "label": "Name", "group": "Names and dates"},
    {
        "question": "When is DMart's 26th Annual General Meeting scheduled?",
        "label": "Date",
        "group": "Names and dates",
    },
    {"question": SAMPLE_QUESTIONS[3], "label": "Should be refused", "group": "Not in the reports"},
    {
        "question": "What was Flipkart's GMV in FY2026?",
        "label": "Should be refused",
        "group": "Not in the reports",
    },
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


def company_dot_info(doc: str, theme: str = "dark") -> tuple[str, str]:
    """Return (short_name, hex_color) from the fixed company allowlist for the active theme."""
    palette = PALETTES.get(theme.lower(), PALETTES["dark"])
    stem = Path(doc).stem
    first_word = stem.split()[0].upper() if stem.split() else ""
    short_name = COMPANY_NAMES.get(first_word, "Report")
    dot_color = palette.get(first_word.lower(), palette["muted"])
    return short_name, dot_color


def format_report_name(doc: str) -> str:
    """Format a PDF filename as '<Company name> <rest of stem>' without the .pdf suffix."""
    stem = Path(doc).stem
    parts = stem.split(None, 1)
    if not parts:
        return stem or doc
    if parts[0].upper() in COMPANY_NAMES:
        short_name, _ = company_dot_info(doc)
        return f"{short_name} {parts[1]}" if len(parts) > 1 else short_name
    return stem


def format_process_steps(result: dict) -> list[str]:
    """Build the 3-step 'How this answer was made' labels strictly from real result metrics."""
    lat = result.get("latency_ms") or {}
    search_s = float(lat.get("retrieval", 0.0)) / 1000.0
    llm_s = float(lat.get("llm", 0.0)) / 1000.0
    n_retrieved = len(result.get("retrieved") or [])
    passage_word = "passage" if n_retrieved == 1 else "passages"

    state = answer_state(result)
    if state == "refused":
        step_3 = f"3 Refused without guessing ({llm_s:.2f} s)"
    elif state == "uncited":
        step_3 = f"3 Wrote an uncited answer ({llm_s:.2f} s)"
    else:
        step_3 = f"3 Wrote an answer with citations ({llm_s:.2f} s)"

    return [
        f"1 Searched all reports ({search_s:.2f} s)",
        f"2 Picked the top {n_retrieved} {passage_word}",
        step_3,
    ]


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
