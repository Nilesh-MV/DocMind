"""Unit tests for PDF ingestion and text cleaning."""

from pathlib import Path
import pymupdf

from docmind.ingest import clean_pages, clean_text, load_pdf, remove_repeated_lines


def test_load_pdf_extracts_pages_with_one_based_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    expected_texts = ["First page content", "Second page content", "Third page content"]

    # Build a synthetic 3-page PDF in tmp_path so tests never depend on real files.
    with pymupdf.open() as doc:
        for line in expected_texts:
            page = doc.new_page()
            page.insert_text((72, 72), line)
        doc.save(pdf_path)

    pages = load_pdf(pdf_path)

    assert len(pages) == 3
    assert [p["page"] for p in pages] == [1, 2, 3]
    assert all(p["doc"] == "sample.pdf" for p in pages)
    for page_dict, expected in zip(pages, expected_texts):
        assert expected in page_dict["text"]


def test_load_pdf_skips_empty_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "with_blank.pdf"

    # Page 2 is intentionally left blank to ensure empty pages are skipped cleanly
    # while original 1-based page numbers are preserved for remaining pages.
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Page one text")
        doc.new_page()  # blank page 2
        doc.new_page().insert_text((72, 72), "Page three text")
        doc.save(pdf_path)

    pages = load_pdf(pdf_path)

    assert len(pages) == 2
    assert [p["page"] for p in pages] == [1, 3]
    assert "Page one text" in pages[0]["text"]
    assert "Page three text" in pages[1]["text"]


def test_clean_text_fixes_ligatures_rupee_unit_controls_hyphens_and_whitespace() -> None:
    raw = (
        "\ufb01nancial \ufb02ow for Class C shares (C in Crores)\x07\x1b\n"
        "organi-\nsation remains well-known   today.\n\n\n\nNext paragraph."
    )
    cleaned = clean_text(raw)

    assert "financial flow" in cleaned
    assert "(₹ in Crores)" in cleaned
    assert "Class C" in cleaned
    assert "\x07" not in cleaned
    assert "\x1b" not in cleaned
    assert "organisation" in cleaned
    assert "well-known" in cleaned
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned


def test_remove_repeated_lines_strips_headers_but_keeps_units() -> None:
    topics = ["revenue", "margins", "store count", "cash flow", "supply chain"]
    pages = [
        {
            "doc": "report.pdf",
            "page": i,
            "text": (
                f"Annual Report 2026 | Page {i}\n"
                "(₹ in Crores)\n"
                f"Discussion on {topics[i - 1]} performance."
            ),
        }
        for i in range(1, 5)
    ]
    # Page 5 omits the repeated header so it appears on 4 of 5 pages (80% >= 30%).
    pages.append(
        {
            "doc": "report.pdf",
            "page": 5,
            "text": f"(₹ in Crores)\nDiscussion on {topics[4]} performance.",
        }
    )

    result = remove_repeated_lines(pages)

    assert len(result) == 5
    for i, page in enumerate(result, start=1):
        assert f"Annual Report 2026 | Page {i}" not in page["text"]
        assert "(₹ in Crores)" in page["text"]
        assert f"Discussion on {topics[i - 1]} performance." in page["text"]


def test_clean_pages_drops_short_pages_and_preserves_page_numbers() -> None:
    pages = [
        {
            "doc": "doc.pdf",
            "page": 1,
            "text": "Header Line\nThis first page has plenty of meaningful content for testing.",
        },
        {
            "doc": "doc.pdf",
            "page": 2,
            "text": "Header Line\nShort.",
        },
        {
            "doc": "doc.pdf",
            "page": 3,
            "text": "Header Line\nThis third page also has enough characters to survive cleaning.",
        },
    ]

    cleaned = clean_pages(pages)

    assert len(cleaned) == 2
    assert [p["page"] for p in cleaned] == [1, 3]
    assert all("Header Line" not in p["text"] for p in cleaned)


def test_clean_text_handles_backticks_and_paren_h_c_rupee_patterns() -> None:
    raw = (
        "(Amounts in ` crores, unless stated otherwise)\n"
        "(H in crore) and (C in Crores) and `66,968 cr\n"
        "Class C shares in Section H stay unchanged."
    )
    cleaned = clean_text(raw)

    assert "(Amounts in ₹ crores, unless stated otherwise)" in cleaned
    assert "(₹ in crore) and (₹ in Crores) and ₹66,968 cr" in cleaned
    assert "Class C shares in Section H stay unchanged." in cleaned


def test_remove_repeated_lines_preserves_backtick_and_case_variant_unit_lines() -> None:
    topics = ["revenue", "margin", "inventory"]
    pages = [
        {
            "doc": "nykaa.pdf",
            "page": i,
            "text": (
                "Repeated Company Header\n"
                "(Amounts in ` crores, unless stated otherwise)\n"
                "` In Crore\n"
                f"Body paragraph about {topics[i - 1]} growth."
            ),
        }
        for i in range(1, 4)
    ]

    without_headers = remove_repeated_lines(pages)
    cleaned = clean_pages(pages)

    for page in without_headers:
        assert "Repeated Company Header" not in page["text"]
        assert "(Amounts in ` crores, unless stated otherwise)" in page["text"]
        assert "` In Crore" in page["text"]

    for page in cleaned:
        assert "(Amounts in ₹ crores, unless stated otherwise)" in page["text"]
        assert "₹ In Crore" in page["text"]
