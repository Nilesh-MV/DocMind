"""Unit tests for embeddings and company prefix formatting."""

import numpy as np
import pytest

from docmind import config
from docmind.embeddings import embed_query, embed_texts, embedding_text


def test_company_label_and_embedding_text(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = {
        "doc": "DMART Annual Report 2026.pdf",
        "page": 1,
        "chunk_id": "DMART Annual Report 2026.pdf::p1::c0",
        "text": "Store count increased.",
    }
    assert config.company_label(chunk["doc"]) == "DMart (Avenue Supermarts)"
    assert config.company_label("unknown_co.pdf") == "UNKNOWN_CO"

    monkeypatch.setattr(config, "USE_COMPANY_PREFIX", True)
    assert embedding_text(chunk) == "Company: DMart (Avenue Supermarts)\nStore count increased."
    # Chunk dict's own text must stay untouched.
    assert chunk["text"] == "Store count increased."

    monkeypatch.setattr(config, "USE_COMPANY_PREFIX", False)
    assert embedding_text(chunk) == "Store count increased."


def test_embed_texts_and_query_normalized_similarity() -> None:
    sentences = [
        "The dog chased the ball",
        "A puppy ran after a toy",
        "The invoice is due on Friday",
    ]
    vecs = embed_texts(sentences)

    assert vecs.shape == (3, 384)
    assert vecs.dtype == np.float32
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Cosine similarity via dot product: dog-puppy must beat dog-invoice.
    sim_dog_puppy = float(vecs[0] @ vecs[1])
    sim_dog_invoice = float(vecs[0] @ vecs[2])
    assert sim_dog_puppy > sim_dog_invoice

    q_vec = embed_query("The dog chased the ball")
    assert q_vec.shape == (1, 384)
    assert q_vec.dtype == np.float32
    assert np.isclose(np.linalg.norm(q_vec[0]), 1.0, atol=1e-5)
