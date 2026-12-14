"""Page-bounded text chunking with clean boundary selection and overlap."""

from collections import defaultdict
from statistics import median

from docmind import config
from docmind.ingest import clean_pages, load_all_pdfs

# Discard tiny trailing fragments that carry too little context to retrieve well.
_MIN_CHUNK_CHARS = 30

# Cut preferences from strongest semantic boundary to weakest.
_SEPARATORS = ("\n\n", "\n", ". ", " ")


def _find_cut(text: str, start: int, max_end: int, min_cut: int) -> int:
    """Pick the latest clean boundary in (min_cut, max_end], or max_end if none fit."""
    for sep in _SEPARATORS:
        # For ". ", search 1 char further so a period right at max_end - 1 can stay in the chunk.
        search_limit = max_end + 1 if sep == ". " else max_end
        pos = text.rfind(sep, min_cut, search_limit)
        if pos != -1:
            # Keep the period with the left chunk, but drop pure whitespace separators.
            return pos + 1 if sep == ". " else pos
    return max_end


def _next_start(text: str, prev_start: int, end: int, chunk_overlap: int) -> int:
    """Advance start for the next chunk with ~chunk_overlap chars at a clean word edge."""
    target = max(prev_start + 1, end - chunk_overlap)
    # If target already sits right after whitespace, we can start cleanly right there.
    if target < end and text[target - 1].isspace():
        next_pos = target
    else:
        # Move forward to the next whitespace so the new chunk does not begin mid-word.
        ws = -1
        for i in range(target, end):
            if text[i].isspace():
                ws = i
                break
        next_pos = ws + 1 if ws != -1 else target

    while next_pos < end and text[next_pos].isspace():
        next_pos += 1

    # Always move strictly forward past prev_start (and keep overlap if skipping spaces hit end).
    if next_pos >= end:
        return max(prev_start + 1, target)
    return next_pos


def _split_page_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single page's text into overlapping chunks <= chunk_size chars."""
    text = text.strip()
    if len(text) < _MIN_CHUNK_CHARS:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        # Skip leading whitespace so chunk lengths count real content.
        while start < text_len and text[start].isspace():
            start += 1
        if start >= text_len:
            break

        max_end = min(start + chunk_size, text_len)
        if max_end == text_len:
            end = text_len
        else:
            # Require the cut to exceed start + chunk_overlap so the next chunk always moves forward.
            min_cut = start + chunk_overlap + 1
            end = _find_cut(text, start, max_end, min_cut)

        piece = text[start:end].strip()
        if len(piece) >= _MIN_CHUNK_CHARS:
            chunks.append(piece)

        # Once we reach the end of the page, stop so we never re-emit the tail.
        if end >= text_len:
            break

        start = _next_start(text, start, end, chunk_overlap)

    return chunks


def chunk_pages(
    pages: list[dict],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Chunk cleaned page dicts one page at a time so chunks never cross page boundaries."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be >= 0 and < chunk_size ({chunk_size})"
        )

    all_chunks: list[dict] = []
    for page in pages:
        doc_name = page["doc"]
        page_num = page["page"]
        pieces = _split_page_text(page["text"], chunk_size, chunk_overlap)
        for idx, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "doc": doc_name,
                    "page": page_num,
                    "chunk_id": f"{doc_name}::p{page_num}::c{idx}",
                    "text": piece,
                }
            )

    return all_chunks


if __name__ == "__main__":
    raw_pages = load_all_pdfs()
    cleaned_pages = clean_pages(raw_pages)
    chunks = chunk_pages(cleaned_pages)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk["doc"]].append(chunk)

    print("=" * 80)
    print("CHUNKING SUMMARY")
    print("=" * 80)

    total_under_100 = 0
    for doc_name, doc_chunks in grouped.items():
        lengths = [len(c["text"]) for c in doc_chunks]
        under_100 = sum(1 for length in lengths if length < 100)
        total_under_100 += under_100
        avg_len = sum(lengths) / len(lengths)
        print(f"\nDocument: {doc_name}")
        print(f"  Chunks: {len(doc_chunks)}")
        print(
            f"  Length (chars) -> min: {min(lengths)}, median: {median(lengths):.1f}, "
            f"max: {max(lengths)}, avg: {avg_len:.1f}"
        )
        print(f"  Chunks under 100 chars: {under_100}")

    print(f"\nTotal chunks across all documents: {len(chunks)}")
    print(f"Total chunks under 100 chars: {total_under_100}")

    sample_targets = [
        "DMART Annual Report 2026.pdf",
        "NYKAA Annual Report 2026.pdf",
        "TRENT Annual Report 2026.pdf",
    ]
    for doc_name in sample_targets:
        doc_chunks = grouped.get(doc_name, [])
        if not doc_chunks:
            continue
        n = len(doc_chunks)
        # Pick 3 evenly spaced positions across the document (25%, 50%, 75%).
        indices = sorted({n // 4, n // 2, (3 * n) // 4})
        print("=" * 80)
        print(f"SAMPLE CHUNKS: {doc_name}")
        for idx in indices:
            chunk = doc_chunks[idx]
            print("-" * 80)
            print(
                f"doc: {chunk['doc']} | page: {chunk['page']} | "
                f"chunk_id: {chunk['chunk_id']} | len: {len(chunk['text'])}"
            )
            print("-" * 80)
            print(chunk["text"])
