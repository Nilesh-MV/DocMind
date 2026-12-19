"""Offline unit tests for in-memory retrieval experiments and parameterized helpers."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from docmind import config, embeddings, experiments, store


def test_embedding_text_and_build_index_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = {
        "doc": "DMART Annual Report 2026.pdf",
        "page": 5,
        "chunk_id": "DMART::p5::c0",
        "text": "Operated 500 stores across India.",
    }

    monkeypatch.setattr(config, "USE_COMPANY_PREFIX", True)
    assert embeddings.embedding_text(chunk) == (
        "Company: DMart (Avenue Supermarts)\nOperated 500 stores across India."
    )
    assert embeddings.embedding_text(chunk, use_prefix=False) == "Operated 500 stores across India."
    assert config.USE_COMPANY_PREFIX is True

    captured: list[list[str]] = []

    def fake_embed_texts(texts: list[str]) -> np.ndarray:
        captured.append(texts)
        return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(store, "embed_texts", fake_embed_texts)

    idx_default = store.build_index([chunk])
    idx_no_prefix = store.build_index([chunk], use_prefix=False)

    assert captured[0] == [
        "Company: DMart (Avenue Supermarts)\nOperated 500 stores across India."
    ]
    assert captured[1] == ["Operated 500 stores across India."]
    assert config.USE_COMPANY_PREFIX is True

    results = store.search_in_memory(
        idx_default,
        [chunk],
        "stores",
        k=3,
        embed_fn=lambda _: np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )
    assert len(results) == 1
    assert results[0]["chunk_id"] == "DMART::p5::c0"
    assert idx_no_prefix.ntotal == 1


def test_compute_flips_reports_gained_and_lost_ids() -> None:
    baseline = {
        "per_question_ranks": [
            {"id": "Q1", "page_rank": 1, "chunk_rank": 1},   # hit -> stays hit
            {"id": "Q2", "page_rank": 7, "chunk_rank": 7},   # miss -> gained
            {"id": "Q3", "page_rank": 3, "chunk_rank": 3},   # hit -> lost
            {"id": "Q4", "page_rank": None, "chunk_rank": None},  # miss -> stays miss
        ]
    }
    experiment = {
        "per_question_ranks": [
            {"id": "Q1", "page_rank": 2, "chunk_rank": 2},
            {"id": "Q2", "page_rank": 4, "chunk_rank": 4},
            {"id": "Q3", "page_rank": 6, "chunk_rank": 6},
            {"id": "Q4", "page_rank": None, "chunk_rank": None},
        ]
    }

    gained, lost = experiments.compute_flips(baseline, experiment, cutoff=5)
    assert gained == ["Q2"]
    assert lost == ["Q3"]


def test_run_experiment_and_save_results_do_not_touch_data_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "LLM_API_KEY", "secret-key-never-written")
    index_dir_before = sorted(p.name for p in config.INDEX_DIR.iterdir())
    index_mtimes_before = {
        p.name: p.stat().st_mtime_ns for p in config.INDEX_DIR.iterdir()
    }

    pages = [
        {
            "doc": "DMART Annual Report 2026.pdf",
            "page": 5,
            "text": "DMart operated 500 stores across 15 states and NCR during FY26.",
        },
        {
            "doc": "TRENT Annual Report 2026.pdf",
            "page": 127,
            "text": "Trent reported standalone total income of 20,075.87 crore.",
        },
    ]
    questions = [
        {
            "id": "Q1",
            "type": "prose",
            "question": "How many stores does DMart operate?",
            "answerable": True,
            "doc": "DMART Annual Report 2026.pdf",
            "acceptable_pages": [5],
            "evidence_regex": r"500 stores",
        },
        {
            "id": "Q2",
            "type": "numeric",
            "question": "What was Trent's total income?",
            "answerable": True,
            "doc": "TRENT Annual Report 2026.pdf",
            "acceptable_pages": [127],
            "evidence_regex": r"20,075\.87",
        },
    ]

    def fake_build(chunks: list[dict], use_prefix: bool | None = None) -> dict:
        return {"chunks": chunks, "use_prefix": use_prefix}

    def fake_search(index: dict, chunks: list[dict], query: str, k: int = 10) -> list[dict]:
        # Match DMart first for Q1, miss for Q2 when prefix is False.
        if "DMart" in query:
            return [{**chunks[0], "score": 0.9, "rank": 1}]
        if index["use_prefix"]:
            return [{**chunks[1], "score": 0.85, "rank": 1}]
        return [{**chunks[0], "score": 0.5, "rank": 1}]

    res1 = experiments.run_experiment(
        "baseline",
        chunk_size=600,
        overlap=100,
        use_prefix=True,
        cleaned_pages=pages,
        questions=questions,
        build_index_fn=fake_build,
        search_fn=fake_search,
    )
    res2 = experiments.run_experiment(
        "prefix_off",
        chunk_size=600,
        overlap=100,
        use_prefix=False,
        cleaned_pages=pages,
        questions=questions,
        build_index_fn=fake_build,
        search_fn=fake_search,
    )

    csv_path, ranks_1 = experiments.save_experiment_results(
        res1, results_dir=tmp_path, timestamp="20261217-160000"
    )
    _, ranks_2 = experiments.save_experiment_results(
        res2, results_dir=tmp_path, timestamp="20261217-160000"
    )

    # Header appears exactly once and there are two experiment rows.
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        all_rows = list(csv.reader(handle))
    assert len(all_rows) == 3
    assert all_rows[0][1] == "name"
    assert [all_rows[1][1], all_rows[2][1]] == ["baseline", "prefix_off"]

    ranks_text = ranks_1.read_text(encoding="utf-8") + ranks_2.read_text(encoding="utf-8")
    assert "secret-key-never-written" not in ranks_text
    assert json.loads(ranks_1.read_text(encoding="utf-8"))["name"] == "baseline"

    # Verify nothing under data/index/ was added, deleted, or modified.
    assert sorted(p.name for p in config.INDEX_DIR.iterdir()) == index_dir_before
    assert {
        p.name: p.stat().st_mtime_ns for p in config.INDEX_DIR.iterdir()
    } == index_mtimes_before


def test_compare_experiments_reports_flips_and_right_page_wrong_passage() -> None:
    baseline = {
        "name": "baseline",
        "ranks": [
            {"id": "Q1", "page_rank": 1, "chunk_rank": 1},     # both stay hit
            {"id": "Q2", "page_rank": 2, "chunk_rank": None},  # right page, wrong passage in baseline; chunk gained in exp
            {"id": "Q3", "page_rank": None, "chunk_rank": None},  # page gained, chunk stays miss -> right page wrong passage in exp
            {"id": "Q4", "page_rank": 4, "chunk_rank": 4},     # page+chunk lost in exp
        ],
    }
    exp = {
        "name": "chunk_400",
        "ranks": [
            {"id": "Q1", "page_rank": 1, "chunk_rank": 2},
            {"id": "Q2", "page_rank": 3, "chunk_rank": 3},
            {"id": "Q3", "page_rank": 2, "chunk_rank": 8},
            {"id": "Q4", "page_rank": 7, "chunk_rank": None},
        ],
    }

    report = experiments.compare_experiments(baseline, exp)

    assert "baseline       -> page hit@5: 3/4, chunk hit@5: 2/4" in report
    assert "chunk_400      -> page hit@5: 3/4, chunk hit@5: 2/4" in report
    assert "GAINED: ['Q3']" in report
    assert "LOST  : ['Q4']" in report
    assert "GAINED: ['Q2']" in report
    assert "baseline      : ['Q2']" in report
    assert "chunk_400     : ['Q3']" in report
    # Flipped questions Q2, Q3, Q4 appear with "-" for None; non-flipped Q1 is excluded.
    assert "Q1:" not in report
    assert "Q2: baseline(page=2, chunk=-) -> chunk_400(page=3, chunk=3)" in report
    assert "Q3: baseline(page=-, chunk=-) -> chunk_400(page=2, chunk=8)" in report
    assert "Q4: baseline(page=4, chunk=4) -> chunk_400(page=7, chunk=-)" in report


def test_questions_flag_and_conditional_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    custom_questions_path = tmp_path / "heldout_sample.json"
    custom_questions = [
        {
            "id": "H1",
            "type": "numeric",
            "question": "What was Trent income?",
            "answerable": True,
            "doc": "TRENT Annual Report 2026.pdf",
            "acceptable_pages": [10],
            "evidence_regex": r"20,075\.87",
        },
        {
            "id": "H2",
            "type": "keyword",
            "question": "What is DMart CIN?",
            "answerable": True,
            "doc": "DMART Annual Report 2026.pdf",
            "acceptable_pages": [20],
            "evidence_regex": r"L51900MH",
        },
    ]
    custom_questions_path.write_text(json.dumps(custom_questions), encoding="utf-8")

    # 1. Conditional warning check: warns only when default questions file != 18/23.
    fake_baseline = {
        "name": "baseline",
        "questions_file": "questions.json",
        "answerable_count": 2,
        "page_hit_at_5": 0.5,
        "chunk_hit_at_5": 0.5,
    }
    default_msg = experiments._check_baseline(fake_baseline, is_default_questions=True)
    assert default_msg is not None and "WARNING" in default_msg and "1/2" in default_msg

    ok_default = {
        "name": "baseline",
        "questions_file": "questions.json",
        "answerable_count": 23,
        "page_hit_at_5": 18 / 23,
        "chunk_hit_at_5": 17 / 23,
    }
    assert experiments._check_baseline(ok_default, is_default_questions=True) is None

    # 2. End-to-end main() with --only hybrid --questions <custom> using fake data (no models).
    results_dir = tmp_path / "results"
    monkeypatch.setattr(experiments, "_DEFAULT_RESULTS_DIR", results_dir)
    monkeypatch.setattr(experiments.ingest, "load_all_pdfs", lambda: [{"doc": "x", "page": 1, "text": "x"}])
    monkeypatch.setattr(experiments.ingest, "clean_pages", lambda pages: pages)
    monkeypatch.setattr(experiments.embeddings, "load_model", lambda: None)

    def fake_run_experiment(
        name: str,
        chunk_size: int,
        overlap: int,
        use_prefix: bool,
        cleaned_pages: list[dict] | None = None,
        questions: list[dict] | None = None,
        questions_file: str = "questions.json",
        **_: object,
    ) -> dict:
        assert questions is not None and [q["id"] for q in questions] == ["H1", "H2"]
        assert questions_file == "heldout_sample.json"
        if name == "baseline":
            # H1 is chunk-hit in baseline but lost in hybrid; H2 is missed in baseline and gained in hybrid.
            ranks = [
                {"id": "H1", "page_rank": 1, "chunk_rank": 1},
                {"id": "H2", "page_rank": 7, "chunk_rank": 7},
            ]
            return {
                "name": "baseline",
                "chunk_size": chunk_size,
                "overlap": overlap,
                "use_prefix": use_prefix,
                "n_chunks": 10,
                "answerable_count": 2,
                "page_hit_at_1": 0.5,
                "page_hit_at_3": 0.5,
                "page_hit_at_5": 0.5,
                "page_hit_at_10": 1.0,
                "chunk_hit_at_1": 0.5,
                "chunk_hit_at_3": 0.5,
                "chunk_hit_at_5": 0.5,
                "chunk_hit_at_10": 1.0,
                "page_mrr": 0.571,
                "chunk_mrr": 0.571,
                "seconds": 0.1,
                "git_hash": "abc1234",
                "questions_file": questions_file,
                "per_question_ranks": ranks,
            }
        ranks = [
            {"id": "H1", "page_rank": 6, "chunk_rank": 6},
            {"id": "H2", "page_rank": 2, "chunk_rank": 2},
        ]
        return {
            "name": name,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "use_prefix": use_prefix,
            "n_chunks": 10,
            "answerable_count": 2,
            "page_hit_at_1": 0.0,
            "page_hit_at_3": 0.5,
            "page_hit_at_5": 0.5,
            "page_hit_at_10": 1.0,
            "chunk_hit_at_1": 0.0,
            "chunk_hit_at_3": 0.5,
            "chunk_hit_at_5": 0.5,
            "chunk_hit_at_10": 1.0,
            "page_mrr": 0.333,
            "chunk_mrr": 0.333,
            "seconds": 0.2,
            "git_hash": "abc1234",
            "questions_file": questions_file,
            "per_question_ranks": ranks,
        }

    monkeypatch.setattr(experiments, "run_experiment", fake_run_experiment)
    monkeypatch.setattr(
        sys,
        "argv",
        ["docmind.experiments", "--only", "hybrid", "--questions", str(custom_questions_path)],
    )

    experiments.main()
    out = capsys.readouterr().out

    assert "WARNING" not in out
    assert "Baseline (heldout_sample.json): page hit@5=1/2, chunk hit@5=1/2" in out
    assert "chunk hit@5=1/2, page MRR=0.571, chunk MRR=0.571" in out
    assert "chunk hit@5=1/2, page MRR=0.333, chunk MRR=0.333" in out
    assert "Flips vs baseline (chunk hit@5):" in out
    assert "GAINED=['H2'] | LOST=['H1']" in out

    csv_file = results_dir / "experiments.csv"
    with csv_file.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert [r["questions_file"] for r in rows] == ["heldout_sample.json", "heldout_sample.json"]

    json_files = sorted(p.name for p in results_dir.glob("*_exp_*.json"))
    assert len(json_files) == 2
    assert all("heldout_sample" in name for name in json_files)
