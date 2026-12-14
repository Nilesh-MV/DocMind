"""Unit tests for page-bounded chunking."""

import pytest

from docmind.chunking import chunk_pages


def test_short_page_produces_single_chunk() -> None:
    pages = [
        {
            "doc": "report.pdf",
            "page": 1,
            "text": "Avenue Supermarts opened new stores across western India this year.",
        }
    ]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=40)

    assert len(chunks) == 1
    assert chunks[0]["doc"] == "report.pdf"
    assert chunks[0]["page"] == 1
    assert chunks[0]["chunk_id"] == "report.pdf::p1::c0"
    assert chunks[0]["text"] == pages[0]["text"]


def test_long_page_splits_into_overlapping_bounded_chunks() -> None:
    sentences = [
        f"Sentence number {i} reports steady revenue growth across retail stores."
        for i in range(1, 15)
    ]
    pages = [{"doc": "annual.pdf", "page": 4, "text": " ".join(sentences)}]

    chunks = chunk_pages(pages, chunk_size=180, chunk_overlap=45)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= 180
        assert chunk["doc"] == "annual.pdf"
        assert chunk["page"] == 4

    # Check that consecutive chunks share overlapping text from the end of chunk i
    # at the start of chunk i + 1.
    for left, right in zip(chunks, chunks[1:]):
        overlap_found = any(
            right["text"].startswith(left["text"][k:])
            for k in range(len(left["text"]))
            if len(left["text"]) - k >= 10
        )
        assert overlap_found


def test_chunk_ids_are_unique_and_stable_across_runs() -> None:
    pages = [
        {
            "doc": "doc_a.pdf",
            "page": 1,
            "text": " ".join([f"Alpha word {i}" for i in range(40)]),
        },
        {
            "doc": "doc_a.pdf",
            "page": 2,
            "text": " ".join([f"Beta word {i}" for i in range(40)]),
        },
        {
            "doc": "doc_b.pdf",
            "page": 1,
            "text": " ".join([f"Gamma word {i}" for i in range(40)]),
        },
    ]

    run_one = chunk_pages(pages, chunk_size=120, chunk_overlap=30)
    run_two = chunk_pages(pages, chunk_size=120, chunk_overlap=30)

    ids_one = [c["chunk_id"] for c in run_one]
    ids_two = [c["chunk_id"] for c in run_two]

    assert len(ids_one) == len(set(ids_one))
    assert ids_one == ids_two


def test_invalid_chunk_parameters_raise_value_error() -> None:
    pages = [{"doc": "a.pdf", "page": 1, "text": "Valid text longer than thirty chars."}]

    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=100, chunk_overlap=120)

    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=0, chunk_overlap=0)


def test_chunks_never_span_two_pages() -> None:
    pages = [
        {
            "doc": "report.pdf",
            "page": 1,
            "text": "PageOneMarker " + " ".join(["first"] * 25),
        },
        {
            "doc": "report.pdf",
            "page": 2,
            "text": "PageTwoMarker " + " ".join(["second"] * 25),
        },
    ]

    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=20)
    page_one_chunks = [c for c in chunks if c["page"] == 1]
    page_two_chunks = [c for c in chunks if c["page"] == 2]

    assert page_one_chunks and page_two_chunks
    assert all("PageTwoMarker" not in c["text"] for c in page_one_chunks)
    assert all("PageOneMarker" not in c["text"] for c in page_two_chunks)


def test_text_without_spaces_terminates_and_respects_chunk_size() -> None:
    pages = [{"doc": "dense.pdf", "page": 1, "text": "x" * 250}]

    chunks = chunk_pages(pages, chunk_size=80, chunk_overlap=20)

    assert len(chunks) >= 3
    assert all(len(c["text"]) <= 80 for c in chunks)
    # Consecutive chunks overlap by 20 characters even without whitespace boundaries.
    assert chunks[1]["text"].startswith(chunks[0]["text"][-20:])


def test_short_pages_under_min_chars_are_dropped() -> None:
    pages = [
        {"doc": "a.pdf", "page": 1, "text": "Too short."},
        {
            "doc": "a.pdf",
            "page": 2,
            "text": "This second page clearly exceeds thirty characters in total length.",
        },
    ]

    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)

    assert len(chunks) == 1
    assert chunks[0]["page"] == 2
