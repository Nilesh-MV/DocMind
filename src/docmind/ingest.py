"""PDF ingestion and text cleaning using PyMuPDF (with 1-based page citations)."""

from collections import Counter, defaultdict
import logging
from pathlib import Path
import re
import unicodedata
import pymupdf

from docmind import config

logger = logging.getLogger(__name__)

# Units that often sit at the top/bottom of financial tables and must never be
# mistaken for boilerplate page headers or footers.
_UNIT_WORD_RE = re.compile(
    r"\b(?:crores?|lakhs?|millions?|billions?)\b", re.IGNORECASE
)

# Match "(C in ..." or "(H in ..." only before scale units so normal C/H text stays intact.
_PAREN_RUPEE_RE = re.compile(
    r"\([CH]\s+in(?=\s+(?:crores?|lakhs?|millions?)\b)", re.IGNORECASE
)


def load_pdf(path: str | Path) -> list[dict]:
    """Extract raw text per non-empty page from a single PDF."""
    pdf_path = Path(path)
    pages: list[dict] = []

    # Use a context manager so PyMuPDF releases the file handle immediately,
    # even if reading a page raises an exception.
    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc):
            text = page.get_text()
            # Skip scanned/blank pages that contain no extractable text so
            # downstream steps never index empty chunks.
            if not text.strip():
                continue
            pages.append(
                {
                    # Store only the filename so citations stay clean and portable.
                    "doc": pdf_path.name,
                    # Convert 0-based index to 1-based page number for user citations.
                    "page": page_index + 1,
                    "text": text,
                }
            )

    return pages


def _list_pdfs(pdf_dir: str | Path) -> list[Path]:
    """Return sorted PDF paths in pdf_dir, failing loudly if none exist."""
    folder = Path(pdf_dir)
    # Sort paths so ingestion order and index IDs are reproducible across runs.
    pdf_paths = (
        sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
        if folder.exists()
        else []
    )
    # Fail early with a clear message instead of silently returning an empty list.
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {folder}")
    return pdf_paths


def load_all_pdfs(pdf_dir: str | Path = config.PDF_DIR) -> list[dict]:
    """Load all PDFs in a folder in sorted order and combine their page dicts."""
    all_pages: list[dict] = []
    for pdf_path in _list_pdfs(pdf_dir):
        all_pages.extend(load_pdf(pdf_path))
    return all_pages


def clean_text(text: str) -> str:
    """Normalize extracted PDF text without altering semantic content."""
    # 1. Collapse ligatures (fi, fl) and compatibility glyphs into standard characters.
    text = unicodedata.normalize("NFKC", text)

    # 2. Repair PDF rupee glyphs: some fonts map ₹ to "`", or "(₹ in ...)" to "(C/H in ...)".
    text = text.replace("`", "₹")
    text = _PAREN_RUPEE_RE.sub("(₹ in", text)

    # 3. Strip control characters (0-8, 11-31) while keeping tabs (\t=9) and newlines (\n=10).
    text = re.sub(r"[\x00-\x08\x0b-\x1f]", "", text)

    # 4. Rejoin words broken across lines by a soft hyphenation split, leaving
    #    true compound words like "well-known" intact.
    text = re.sub(r"([A-Za-z])-[ \t]*\n[ \t]*([a-z])", r"\1\2", text)

    # 5. Normalize horizontal spacing and excessive blank lines for clean chunking.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_edge_line(line: str) -> str:
    """Mask digits so varying page/year numbers still match as one header template."""
    return re.sub(r"\d", "#", line.strip())


def _is_protected_unit_line(line: str) -> bool:
    """Return True if the line carries table scale metadata that must be kept."""
    return bool(_UNIT_WORD_RE.search(line))


def _edge_line_indices(lines: list[str]) -> set[int]:
    """Return indices of the first 3 and last 3 non-empty lines on a page."""
    # Ignoring blank padding lines ensures real headers/footers are still inspected.
    non_empty = [idx for idx, ln in enumerate(lines) if ln.strip()]
    return set(non_empty[:3] + non_empty[-3:])


def _find_repeated_lines(pages: list[dict]) -> Counter[str]:
    """Count normalized edge lines appearing on >=30% (and >=2) of a document's pages."""
    # A single-page document cannot have cross-page repeated boilerplate.
    if len(pages) < 2:
        return Counter()

    page_counts: Counter[str] = Counter()
    for page in pages:
        lines = page["text"].splitlines()
        seen_on_page: set[str] = set()
        for idx in _edge_line_indices(lines):
            line = lines[idx]
            if _is_protected_unit_line(line):
                continue
            normalized = _normalize_edge_line(line)
            if normalized:
                seen_on_page.add(normalized)
        for normalized in seen_on_page:
            page_counts[normalized] += 1

    threshold = 0.30 * len(pages)
    return Counter(
        {
            line: count
            for line, count in page_counts.items()
            if count >= 2 and count >= threshold
        }
    )


def remove_repeated_lines(pages: list[dict]) -> list[dict]:
    """Strip boilerplate headers/footers from edge positions of a single document's pages."""
    repeated_counts = _find_repeated_lines(pages)
    if repeated_counts:
        top_10 = repeated_counts.most_common(10)
        logger.info("Top removed repeated lines: %s", top_10)

    repeated_set = set(repeated_counts)
    cleaned_pages: list[dict] = []

    for page in pages:
        lines = page["text"].splitlines()
        edge_indices = _edge_line_indices(lines) if repeated_set else set()
        kept_lines = [
            line
            for idx, line in enumerate(lines)
            if not (
                idx in edge_indices
                and not _is_protected_unit_line(line)
                and _normalize_edge_line(line) in repeated_set
            )
        ]
        # Build a new dict so callers can still inspect the raw input pages unchanged.
        cleaned_pages.append(
            {
                "doc": page["doc"],
                "page": page["page"],
                "text": "\n".join(kept_lines),
            }
        )

    return cleaned_pages


def clean_pages(pages: list[dict]) -> list[dict]:
    """Remove per-document boilerplate, clean text, and drop near-empty pages."""
    # Group by document so one report's headers never affect another report's threshold.
    grouped: dict[str, list[dict]] = defaultdict(list)
    for page in pages:
        grouped[page["doc"]].append(page)

    cleaned: list[dict] = []
    for doc_pages in grouped.values():
        without_headers = remove_repeated_lines(doc_pages)
        for page in without_headers:
            text = clean_text(page["text"])
            # Drop pages with too little text (e.g., cover/divider pages) after cleaning.
            if len(text) < config.MIN_PAGE_CHARS:
                continue
            cleaned.append(
                {
                    "doc": page["doc"],
                    "page": page["page"],
                    "text": text,
                }
            )

    return cleaned


if __name__ == "__main__":
    all_raw_pages: list[dict] = []

    for pdf_path in _list_pdfs(config.PDF_DIR):
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)

        pages = load_pdf(pdf_path)
        all_raw_pages.extend(pages)
        skipped_pages = total_pages - len(pages)

        print("=" * 80)
        print(f"File: {pdf_path.name}")
        print(f"Total pages: {total_pages} | Empty/skipped pages: {skipped_pages}")

        if not pages:
            print("No extractable text found in this document.")
            continue

        sample_indices = [
            ("FIRST", 0),
            ("MIDDLE", len(pages) // 2),
            ("LAST", len(pages) - 1),
        ]
        for label, idx in sample_indices:
            sample = pages[idx]
            print("-" * 80)
            print(f"[{label} EXTRACTED PAGE — Page {sample['page']}]")
            print("-" * 80)
            print(sample["text"])

    print("=" * 80)
    print("CLEANING SUMMARY")
    print("=" * 80)

    grouped_raw: dict[str, list[dict]] = defaultdict(list)
    for p in all_raw_pages:
        grouped_raw[p["doc"]].append(p)

    all_cleaned_pages = clean_pages(all_raw_pages)
    grouped_cleaned: dict[str, list[dict]] = defaultdict(list)
    for p in all_cleaned_pages:
        grouped_cleaned[p["doc"]].append(p)

    for doc_name, raw_doc_pages in grouped_raw.items():
        cleaned_doc_pages = grouped_cleaned.get(doc_name, [])
        chars_before = sum(len(p["text"]) for p in raw_doc_pages)
        chars_after = sum(len(p["text"]) for p in cleaned_doc_pages)
        top_removed = _find_repeated_lines(raw_doc_pages).most_common(10)

        print(f"\nDocument: {doc_name}")
        print(f"  Pages: {len(raw_doc_pages)} -> {len(cleaned_doc_pages)}")
        print(f"  Total characters: {chars_before:,} -> {chars_after:,}")
        print("  Top 10 removed repeated lines:")
        if not top_removed:
            print("    (none)")
        for rank, (line_template, count) in enumerate(top_removed, start=1):
            print(f"    {rank}. [{count} pages] {line_template}")

        # Show up to 10 sample contexts where "`" was replaced with "₹".
        backtick_samples: list[str] = []
        for p in raw_doc_pages:
            raw_text = unicodedata.normalize("NFKC", p["text"])
            pos = raw_text.find("`")
            if pos == -1:
                continue
            start = max(0, pos - 30)
            end = min(len(raw_text), pos + 31)
            before_ctx = raw_text[start:end].replace("\n", "\\n")
            after_ctx = before_ctx.replace("`", "₹")
            backtick_samples.append(
                f"p.{p['page']}: {before_ctx!r} -> {after_ctx!r}"
            )
            if len(backtick_samples) >= 10:
                break

        # If fewer than 10 distinct pages had backticks, gather more from all occurrences.
        if len(backtick_samples) < 10:
            backtick_samples = []
            for p in raw_doc_pages:
                raw_text = unicodedata.normalize("NFKC", p["text"])
                idx = 0
                while len(backtick_samples) < 10:
                    pos = raw_text.find("`", idx)
                    if pos == -1:
                        break
                    start = max(0, pos - 30)
                    end = min(len(raw_text), pos + 31)
                    before_ctx = raw_text[start:end].replace("\n", "\\n")
                    after_ctx = before_ctx.replace("`", "₹")
                    backtick_samples.append(
                        f"p.{p['page']}: {before_ctx!r} -> {after_ctx!r}"
                    )
                    idx = pos + 1
                if len(backtick_samples) >= 10:
                    break

        print("  Sample backtick -> ₹ replacements:")
        if not backtick_samples:
            print("    (none found)")
        for i, sample in enumerate(backtick_samples, start=1):
            print(f"    {i}. {sample}")

    # Before/After comparison for specific inspection pages requested by the user.
    raw_lookup = {(p["doc"], p["page"]): p["text"] for p in all_raw_pages}
    cleaned_lookup = {(p["doc"], p["page"]): p["text"] for p in all_cleaned_pages}

    targets = [
        ("DMART Annual Report 2026.pdf", 138),
        ("TRENT Annual Report 2026.pdf", 133),
    ]
    for doc_name, page_num in targets:
        print("=" * 80)
        print(f"BEFORE vs AFTER: {doc_name} (Page {page_num})")
        print("-" * 80)
        print("[BEFORE CLEANING]")
        print("-" * 80)
        print(raw_lookup.get((doc_name, page_num), "<page not found>"))
        print("-" * 80)
        print("[AFTER CLEANING]")
        print("-" * 80)
        print(cleaned_lookup.get((doc_name, page_num), "<page dropped or not found>"))
