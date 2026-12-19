"""Offline unit tests for BM25 keyword retrieval and RRF hybrid search."""

import faiss
import numpy as np
import pytest

from docmind import config, embeddings, experiments, retrieval, store


def test_tokenize_keeps_numbers_and_codes_drops_stopwords_and_strips_plurals() -> None:
    text = "What were the 20,075.87 crores in FY26 over 500 stores and EPS?"
    tokens = retrieval.tokenize(text)

    assert tokens == ["20,075.87", "crore", "fy26", "over", "500", "store", "eps"]


def test_rrf_fuse_exact_scores_ordering_and_tie_breaking() -> None:
    # Worked-by-hand example with k_const=60:
    # - "c_both": rank 2 in list1 (1/62) + rank 2 in list2 (1/62) = 2/62 (beats single-list rank 1 = 1/61!)
    # - "a_only": rank 1 in list1 -> 1/61, best_rank=1
    # - "b_only": rank 1 in list2 -> 1/61, best_rank=1 (tie breaks by chunk_id: "a_only" < "b_only")
    # - "d_only": rank 3 in list1 -> 1/63
    fused = retrieval.rrf_fuse(
        [
            ["a_only", "c_both", "d_only"],
            ["b_only", "c_both"],
        ],
        k_const=60,
        top_n=4,
    )

    assert [cid for cid, _ in fused] == ["c_both", "a_only", "b_only", "d_only"]
    scores = dict(fused)
    assert scores["c_both"] == pytest.approx(2.0 / 62.0)
    assert scores["a_only"] == pytest.approx(1.0 / 61.0)
    assert scores["b_only"] == pytest.approx(1.0 / 61.0)
    assert scores["d_only"] == pytest.approx(1.0 / 63.0)


def test_bm25_and_hybrid_search_return_standard_format_without_touching_index_dir() -> None:
    index_dir_before = sorted(p.name for p in config.INDEX_DIR.iterdir())
    index_mtimes_before = {
        p.name: p.stat().st_mtime_ns for p in config.INDEX_DIR.iterdir()
    }

    chunks = [
        {
            "doc": "DMART Annual Report 2026.pdf",
            "page": 5,
            "chunk_id": "DMART::p5::c0",
            "text": "Avenue Supermarts operated 500 stores across 15 states.",
        },
        {
            "doc": "NYKAA Annual Report 2026.pdf",
            "page": 3,
            "chunk_id": "NYKAA::p3::c0",
            "text": "Beauty GMV reached 19,963 crore in FY26.",
        },
        {
            "doc": "TRENT Annual Report 2026.pdf",
            "page": 127,
            "chunk_id": "TRENT::p127::c0",
            "text": "Standalone total income was 20,075.87 crore in FY26.",
        },
        {
            "doc": "TRENT Annual Report 2026.pdf",
            "page": 107,
            "chunk_id": "TRENT::p107::c0",
            "text": "The board has seven committees including Audit Committee.",
        },
    ]

    bm25 = retrieval.build_bm25(chunks, use_prefix=True)
    bm25_hits = retrieval.bm25_search_in_memory(
        bm25, chunks, "What was Trent standalone total income 20,075.87?", k=3
    )

    assert bm25_hits
    assert bm25_hits[0]["chunk_id"] == "TRENT::p127::c0"
    assert bm25_hits[0]["rank"] == 1
    assert bm25_hits[0]["score"] > 0.0
    assert set(bm25_hits[0].keys()) == {"doc", "page", "chunk_id", "text", "score", "rank"}

    # Build a tiny 4D dense index favoring chunk 0 slightly, while BM25 strongly favors chunk 2.
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    index = faiss.IndexFlatIP(4)
    index.add(vectors)

    hybrid_hits = retrieval.hybrid_search_in_memory(
        index,
        chunks,
        bm25,
        "Trent total income 20,075.87",
        k=3,
        embed_fn=lambda _: np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )

    assert len(hybrid_hits) == 3
    assert hybrid_hits[0]["chunk_id"] == "TRENT::p127::c0"
    assert [h["rank"] for h in hybrid_hits] == [1, 2, 3]
    for hit in hybrid_hits:
        assert set(hit.keys()) == {
            "doc",
            "page",
            "chunk_id",
            "text",
            "score",
            "dense_score",
            "bm25_score",
            "rank",
        }

    # Verify experiments selection recognizes bm25_only and hybrid with baseline first.
    assert [e["name"] for e in experiments._select_experiments("bm25_only")] == [
        "baseline",
        "bm25_only",
    ]
    assert [e["name"] for e in experiments._select_experiments("hybrid")] == [
        "baseline",
        "hybrid",
    ]

    # Verify nothing under data/index/ was modified.
    assert sorted(p.name for p in config.INDEX_DIR.iterdir()) == index_dir_before
    assert {
        p.name: p.stat().st_mtime_ns for p in config.INDEX_DIR.iterdir()
    } == index_mtimes_before


def test_get_search_fn_dense_hybrid_caching_and_invalid_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert retrieval.get_search_fn("dense") is store.search

    with pytest.raises(ValueError, match="dense.*hybrid"):
        retrieval.get_search_fn("invalid_mode")

    chunks = [
        {
            "doc": "DMART Annual Report 2026.pdf",
            "page": 5,
            "chunk_id": "DMART::p5::c0",
            "text": "DMart operated 500 stores.",
        },
        {
            "doc": "TRENT Annual Report 2026.pdf",
            "page": 127,
            "chunk_id": "TRENT::p127::c0",
            "text": "Trent total income was 20,075.87 crore.",
        },
        {
            "doc": "NYKAA Annual Report 2026.pdf",
            "page": 10,
            "chunk_id": "NYKAA::p10::c0",
            "text": "Nykaa beauty stores expanded.",
        },
        {
            "doc": "NYKAA Annual Report 2026.pdf",
            "page": 12,
            "chunk_id": "NYKAA::p12::c0",
            "text": "Annual board meeting notes.",
        },
    ]
    index = faiss.IndexFlatIP(4)
    index.add(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
    )

    load_calls = 0
    bm25_calls = 0
    seen_use_prefix: list[bool] = []
    real_build_bm25 = retrieval.build_bm25

    def fake_load_index(index_dir=None):
        nonlocal load_calls
        load_calls += 1
        return index, chunks, {"use_company_prefix": False}

    def counted_build_bm25(target_chunks: list[dict], use_prefix: bool = True):
        nonlocal bm25_calls
        bm25_calls += 1
        seen_use_prefix.append(use_prefix)
        return real_build_bm25(target_chunks, use_prefix=use_prefix)

    monkeypatch.setattr(store, "load_index", fake_load_index)
    monkeypatch.setattr(retrieval, "build_bm25", counted_build_bm25)
    monkeypatch.setattr(
        embeddings,
        "embed_query",
        lambda _: np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )

    search_a = retrieval.get_search_fn("hybrid")
    search_b = retrieval.get_search_fn("hybrid")
    assert load_calls == 1
    assert bm25_calls == 1
    assert seen_use_prefix == [False]

    hits = search_a("Trent total income 20,075.87", k=2)
    hits_2 = search_b("DMart 500 stores", k=2)
    assert bm25_calls == 1
    assert [h["chunk_id"] for h in hits] == ["TRENT::p127::c0", "DMART::p5::c0"]
    assert hits_2[0]["chunk_id"] == "DMART::p5::c0"
    assert set(hits[0].keys()) == {
        "doc",
        "page",
        "chunk_id",
        "text",
        "score",
        "dense_score",
        "bm25_score",
        "rank",
    }
