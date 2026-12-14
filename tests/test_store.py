"""Model-free unit tests for FAISS vector store persistence and search."""

import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from docmind import config, store


def test_save_load_and_search_with_unit_vectors(tmp_path: Path) -> None:
    chunks = [
        {"doc": "a.pdf", "page": 1, "chunk_id": "a.pdf::p1::c0", "text": "North"},
        {"doc": "b.pdf", "page": 2, "chunk_id": "b.pdf::p2::c0", "text": "East"},
        {"doc": "c.pdf", "page": 3, "chunk_id": "c.pdf::p3::c0", "text": "Diagonal"},
    ]
    # Hand-crafted 4D unit vectors so we can verify FAISS retrieval without loading a model.
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.6, 0.8, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    index = faiss.IndexFlatIP(4)
    index.add(vectors)

    store.save_index(index, chunks, index_dir=tmp_path)
    loaded_index, loaded_chunks, meta = store.load_index(index_dir=tmp_path)

    assert loaded_index.ntotal == 3
    assert loaded_chunks == chunks
    assert meta["embedding_dim"] == 4

    # Verify chunks.json matches exact index row order on disk.
    saved_chunks = json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))
    assert [c["chunk_id"] for c in saved_chunks] == [c["chunk_id"] for c in chunks]

    # Query along [0, 1, 0, 0]: East (1.0) > Diagonal (0.8) > North (0.0); also k=5 tests -1 padding.
    query_vec = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    results = store.search(
        "east query",
        k=5,
        index_dir=tmp_path,
        embed_fn=lambda _: query_vec,
    )

    assert len(results) == 3
    assert results[0]["chunk_id"] == "b.pdf::p2::c0"
    assert [r["rank"] for r in results] == [1, 2, 3]
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_load_index_raises_on_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing index file"):
        store.load_index(index_dir=tmp_path)


def test_load_index_raises_on_model_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks = [{"doc": "a.pdf", "page": 1, "chunk_id": "a.pdf::p1::c0", "text": "Hello"}]
    index = faiss.IndexFlatIP(4)
    index.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    store.save_index(index, chunks, index_dir=tmp_path)

    monkeypatch.setattr(config, "EMBEDDING_MODEL", "some-other/model")
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        store.load_index(index_dir=tmp_path)
