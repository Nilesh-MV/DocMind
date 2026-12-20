"""Offline unit tests for retrieval and answer evaluation metrics."""

import json
from pathlib import Path

import pytest

from docmind import config, evaluate, generate


def _sample_questions() -> list[dict]:
    return [
        {
            "id": "Q1",
            "type": "numeric",
            "question": "What was revenue?",
            "expected_answer": "100 crore",
            "answerable": True,
            "doc": "A.pdf",
            "page": 5,
            "acceptable_pages": [5],
            "evidence_regex": r"100\s+crore",
        },
        {
            "id": "Q2",
            "type": "prose",
            "question": "How many stores?",
            "expected_answer": "50 stores",
            "answerable": True,
            "doc": "A.pdf",
            "page": 8,
            "acceptable_pages": [8],
            "evidence_regex": r"50 stores",
        },
        {
            "id": "Q3",
            "type": "numeric",
            "question": "What was profit?",
            "expected_answer": "20 crore",
            "answerable": True,
            "doc": "B.pdf",
            "page": 2,
            "acceptable_pages": [2],
            "evidence_regex": r"20 crore",
        },
        {
            "id": "Q4",
            "type": "unanswerable",
            "question": "What is the CEO's pet name?",
            "expected_answer": "Not in docs",
            "answerable": False,
            "doc": None,
            "page": None,
            "acceptable_pages": [],
            "evidence_regex": None,
        },
    ]


def test_page_vs_chunk_hit_rank_differ_and_metrics_exclude_unanswerable() -> None:
    questions = _sample_questions()

    # For Q1: rank 1 is the right page (A.pdf p.5) without the evidence; rank 3 has the evidence.
    # For Q2: rank 2 has both page 8 and "50 stores".
    # For Q3: completely missed in top k.
    # For Q4 (unanswerable): still returns a top-1 score, must be excluded from hit@k and MRR.
    fake_results = {
        "What was revenue?": [
            {"doc": "A.pdf", "page": 5, "score": 0.80, "text": "Intro text on page 5."},
            {"doc": "B.pdf", "page": 1, "score": 0.75, "text": "Other table."},
            {"doc": "A.pdf", "page": 5, "score": 0.70, "text": "Revenue was 100\ncrore."},
        ],
        "How many stores?": [
            {"doc": "B.pdf", "page": 3, "score": 0.78, "text": "Unrelated."},
            {"doc": "A.pdf", "page": 8, "score": 0.76, "text": "Operates 50 stores."},
        ],
        "What was profit?": [
            {"doc": "A.pdf", "page": 1, "score": 0.60, "text": "No profit number."},
        ],
        "What is the CEO's pet name?": [
            {"doc": "A.pdf", "page": 9, "score": 0.40, "text": "Board members."},
        ],
    }

    rows = evaluate.run_retrieval_eval(
        questions,
        search_fn=lambda query, k=10: fake_results[query][:k],
        k=10,
    )

    assert rows[0]["page_rank"] == 1
    assert rows[0]["chunk_rank"] == 3
    assert rows[3]["page_rank"] is None
    assert rows[3]["chunk_rank"] is None

    summary = evaluate.summarize_retrieval(rows)

    # Hand-calculated over the 3 answerable questions:
    # Page ranks: [1, 2, None] -> Hit@1 = 1/3, Hit@3 = 2/3, MRR = (1 + 0.5 + 0) / 3 = 0.5
    # Chunk ranks: [3, 2, None] -> Hit@1 = 0/3, Hit@3 = 2/3, MRR = (1/3 + 1/2 + 0) / 3 = 5/18
    assert summary["page"]["hit_at_1"] == pytest.approx(1 / 3)
    assert summary["page"]["hit_at_3"] == pytest.approx(2 / 3)
    assert summary["page"]["hit_at_5"] == pytest.approx(2 / 3)
    assert summary["page"]["mrr"] == pytest.approx(0.5)

    assert summary["chunk"]["hit_at_1"] == pytest.approx(0.0)
    assert summary["chunk"]["hit_at_3"] == pytest.approx(2 / 3)
    assert summary["chunk"]["mrr"] == pytest.approx(5 / 18)

    # Per-type breakdown: numeric has Q1 (hit) and Q3 (miss) -> 0.5; prose has Q2 (hit) -> 1.0.
    assert summary["hit_at_5_by_type"]["numeric"]["page_hit_at_5"] == pytest.approx(0.5)
    assert summary["hit_at_5_by_type"]["prose"]["page_hit_at_5"] == pytest.approx(1.0)
    assert summary["missed_at_5_ids"] == ["Q3"]
    assert summary["mean_top1_score_unanswerable"] == pytest.approx(0.40)


def test_percentile_linear_interpolation() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert evaluate.percentile(vals, 50) == pytest.approx(30.0)
    assert evaluate.percentile(vals, 95) == pytest.approx(48.0)


def test_run_answer_eval_continues_after_error_and_computes_refusal_metrics() -> None:
    questions = _sample_questions() + [
        {
            "id": "Q5",
            "type": "unanswerable",
            "question": "Who won the World Cup?",
            "expected_answer": "Not in docs",
            "answerable": False,
            "doc": None,
            "page": None,
            "acceptable_pages": [],
            "evidence_regex": None,
        }
    ]

    def fake_pipeline(q_text: str) -> dict:
        if q_text == "How many stores?":
            raise RuntimeError("Simulated API quota error")
        if q_text == "What was revenue?":
            # False refusal on an answerable question.
            return {
                "answer": "I could not find this in the provided documents.",
                "refused": True,
                "uncited": False,
                "sources": [],
                "latency_ms": {"retrieval": 10.0, "llm": 200.0, "total": 210.0},
            }
        if q_text == "What was profit?":
            return {
                "answer": "Profit was 20 crore [1].",
                "refused": False,
                "uncited": False,
                "sources": [{"doc": "B.pdf", "page": 2}],
                "latency_ms": {"retrieval": 20.0, "llm": 400.0, "total": 420.0},
            }
        if q_text == "What is the CEO's pet name?":
            return {
                "answer": "I could not find this in the provided documents.",
                "refused": True,
                "uncited": False,
                "sources": [],
                "latency_ms": {"retrieval": 12.0, "llm": 180.0, "total": 192.0},
            }
        # Q5: unanswerable but model fails to refuse (hallucinates without citation).
        return {
            "answer": "Brazil won.",
            "refused": False,
            "uncited": True,
            "sources": [],
            "latency_ms": {"retrieval": 14.0, "llm": 220.0, "total": 234.0},
        }

    rows = evaluate.run_answer_eval(questions, pipeline_fn=fake_pipeline, delay_seconds=0)
    assert len(rows) == 5
    assert rows[1]["error"] == "Simulated API quota error"

    summary = evaluate.summarize_answers(rows)
    # 2 valid answerable (Q1 refused, Q3 answered) -> false refusal rate = 0.5
    # 2 valid unanswerable (Q4 refused, Q5 answered) -> refusal accuracy = 0.5
    assert summary["error_count"] == 1
    assert summary["false_refusal_rate"] == pytest.approx(0.5)
    assert summary["refusal_accuracy"] == pytest.approx(0.5)
    assert summary["uncited_count"] == 1


def test_save_run_excludes_api_key_and_score_graded_rejects_unknown_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "LLM_API_KEY", "super-secret-do-not-save")
    questions = _sample_questions()[:2]
    r_rows = evaluate.run_retrieval_eval(
        questions,
        search_fn=lambda q, k=10: [{"doc": "A.pdf", "page": 5, "score": 0.9, "text": "100 crore"}],
    )
    r_summary = evaluate.summarize_retrieval(r_rows)
    a_rows = evaluate.run_answer_eval(
        questions,
        pipeline_fn=lambda q: {
            "answer": "100 crore [1].",
            "refused": False,
            "uncited": False,
            "sources": [{"doc": "A.pdf", "page": 5}],
            "latency_ms": {"retrieval": 5.0, "llm": 50.0, "total": 55.0},
        },
        delay_seconds=0,
    )
    a_summary = evaluate.summarize_answers(a_rows)

    saved = evaluate.save_run(
        r_rows,
        r_summary,
        answer_rows=a_rows,
        answer_summary=a_summary,
        results_dir=tmp_path,
        timestamp="20261215-160000",
    )

    summary_text = saved["summary_json"].read_text(encoding="utf-8")
    assert "super-secret-do-not-save" not in summary_text
    assert "LLM_API_KEY" not in summary_text
    parsed = json.loads(summary_text)
    assert parsed["num_questions"] == 2
    assert "CHUNK_SIZE" in parsed["config"]

    answers_text = saved["answers_csv"].read_text(encoding="utf-8")
    assert "grade,notes" in answers_text

    # Write an unknown grade and verify score_graded rejects it clearly.
    bad_csv = tmp_path / "bad_answers.csv"
    bad_csv.write_text(
        "id,type,grade\nQ1,numeric,correct\nQ2,prose,bogus\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown grade 'bogus'"):
        evaluate.score_graded(bad_csv)


def test_format_miss_analysis_lists_misses_and_sorted_table() -> None:
    questions = _sample_questions()[:3] + [_sample_questions()[3]]
    # Q1 hits at rank 1 (should NOT appear in detailed misses);
    # Q2 misses top 5 and hits at rank 6 (should appear with "rank 6");
    # Q3 misses top 10 completely ("not in top 10");
    # Q4 is unanswerable (excluded from misses, shown as "-" in table).
    fake_results = {
        "What was revenue?": [
            {"doc": "A.pdf", "page": 5, "score": 0.90, "text": "Revenue 100 crore."},
        ],
        "How many stores?": [
            {"doc": "A.pdf", "page": i, "score": 0.80 - i * 0.01, "text": f"Wrong page {i}."}
            for i in range(1, 6)
        ]
        + [{"doc": "A.pdf", "page": 8, "score": 0.70, "text": "Operates 50 stores."}],
        "What was profit?": [
            {"doc": "A.pdf", "page": 1, "score": 0.55, "text": "No profit here."},
        ],
        "What is the CEO's pet name?": [
            {"doc": "A.pdf", "page": 2, "score": 0.45, "text": "Board info."},
        ],
    }

    report = evaluate.format_miss_analysis(
        questions,
        search_fn=lambda query, k=10: fake_results[query][:k],
    )

    assert "ID: Q1" not in report
    assert "ID: Q2 | Type: prose" in report
    assert "Best page-hit rank within top 10: rank 6" in report
    assert "ID: Q3 | Type: numeric" in report
    assert "Best page-hit rank within top 10: not in top 10" in report
    assert "page_ok=NO | regex_ok=NO" in report

    # Table must include all 4 questions sorted descending by top-1 score: Q1 (0.90), Q2 (0.79), Q3 (0.55), Q4 (0.45).
    table_section = report.split("ALL QUESTIONS SORTED BY TOP-1 SCORE")[1]
    assert table_section.index("Q1") < table_section.index("Q2") < table_section.index("Q3") < table_section.index("Q4")
    assert "Q4        N        0.4500       -" in table_section


def test_run_answer_eval_resume_skips_finished_and_reruns_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = _sample_questions()[:3]
    answers_path = tmp_path / "run_answers.csv"

    # Q1 is already finished with human review fields; Q2 had an error; Q3 was never run.
    evaluate.save_answers_csv(
        [
            {
                "id": "Q1",
                "type": "numeric",
                "question": "What was revenue?",
                "expected_answer": "100 crore",
                "answerable": True,
                "model_answer": "100 crore [1].",
                "refused": False,
                "uncited": False,
                "cited_sources": "A.pdf p.5",
                "latency_retrieval_ms": 5.0,
                "latency_llm_ms": 100.0,
                "latency_total_ms": 105.0,
                "error": "",
                "grade": "correct",
                "notes": "kept note",
            },
            {
                "id": "Q2",
                "type": "prose",
                "question": "How many stores?",
                "expected_answer": "50 stores",
                "answerable": True,
                "model_answer": "",
                "refused": False,
                "uncited": False,
                "cited_sources": "",
                "latency_retrieval_ms": "",
                "latency_llm_ms": "",
                "latency_total_ms": "",
                "error": "429 rate limit",
                "grade": "",
                "notes": "",
            },
        ],
        answers_path,
    )

    called_questions: list[str] = []

    def fake_pipeline(q_text: str) -> dict:
        called_questions.append(q_text)
        return {
            "answer": f"Answer for {q_text} [1].",
            "refused": False,
            "uncited": False,
            "sources": [{"doc": "A.pdf", "page": 8}],
            "latency_ms": {"retrieval": 10.0, "llm": 190.0, "total": 200.0},
        }

    resume_rows = evaluate.load_answers_csv(answers_path)
    rows = evaluate.run_answer_eval(
        questions,
        pipeline_fn=fake_pipeline,
        delay_seconds=0,
        output_path=answers_path,
        resume_rows=resume_rows,
    )

    # Q1 must be skipped; Q2 (prior error) and Q3 (missing) must be executed.
    assert called_questions == ["How many stores?", "What was profit?"]
    assert [r["id"] for r in rows] == ["Q1", "Q2", "Q3"]

    reloaded = evaluate.load_answers_csv(answers_path)
    assert [r["id"] for r in reloaded] == ["Q1", "Q2", "Q3"]
    assert reloaded[0]["grade"] == "correct"
    assert reloaded[0]["notes"] == "kept note"
    assert reloaded[1]["error"] == ""
    assert reloaded[1]["model_answer"] == "Answer for How many stores? [1]."

    out = capsys.readouterr().out
    assert "Q2 ..." in out
    assert "[2/3] Q2 | 0.2 s | refused=no | uncited=no" in out
    assert "Q1 ..." not in out


def test_run_answer_eval_keyboard_interrupt_saves_partial_and_returns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = _sample_questions()[:3]
    answers_path = tmp_path / "partial_answers.csv"

    def interrupting_pipeline(q_text: str) -> dict:
        if q_text == "How many stores?":
            raise KeyboardInterrupt
        return {
            "answer": "100 crore [1].",
            "refused": False,
            "uncited": False,
            "sources": [{"doc": "A.pdf", "page": 5}],
            "latency_ms": {"retrieval": 10.0, "llm": 100.0, "total": 110.0},
        }

    rows = evaluate.run_answer_eval(
        questions,
        pipeline_fn=interrupting_pipeline,
        delay_seconds=0,
        output_path=answers_path,
    )

    assert len(rows) == 1
    assert rows[0]["id"] == "Q1"

    saved_rows = evaluate.load_answers_csv(answers_path)
    assert len(saved_rows) == 1
    assert saved_rows[0]["id"] == "Q1"

    out = capsys.readouterr().out
    assert "Q1 ..." in out
    assert "[1/3] Q1 | 0.1 s | refused=no | uncited=no" in out
    assert "Interrupted after 1 of 3 questions." in out
    assert f"Resume with: python -m docmind.evaluate --with-llm --resume {answers_path}" in out


def test_daily_quota_stops_immediately_and_saves_full_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    questions = _sample_questions()[:3]
    answers_path = tmp_path / "quota_answers.csv"
    full_quota_msg = (
        "Quota exceeded for metric: generate_content_free_tier_requests, "
        "limit: 20, model: gemini-4-hydrogen, retry in 20h15m23s\n"
        "Extra line from server details."
    )
    calls: list[str] = []

    def quota_pipeline(q_text: str) -> dict:
        calls.append(q_text)
        if len(calls) == 2:
            raise generate.QuotaExceededError(
                full_quota_msg,
                metric="generate_content_free_tier_requests",
                limit=20,
                model="gemini-4-hydrogen",
                retry_delay_seconds=20 * 3600 + 15 * 60 + 23,
                is_daily=True,
            )
        return {
            "answer": "100 crore [1].",
            "refused": False,
            "uncited": False,
            "sources": [{"doc": "A.pdf", "page": 5}],
            "latency_ms": {"retrieval": 5.0, "llm": 95.0, "total": 100.0},
        }

    rows = evaluate.run_answer_eval(
        questions,
        pipeline_fn=quota_pipeline,
        delay_seconds=12.0,
        output_path=answers_path,
        sleep_fn=lambda _: None,
    )

    # Stopped immediately on Q2 (Q3 was never called).
    assert len(calls) == 2
    assert [r["id"] for r in rows] == ["Q1", "Q2"]

    saved = evaluate.load_answers_csv(answers_path)
    assert len(saved) == 2
    assert saved[0]["llm_model"] == "gemini-4-hydrogen"
    assert saved[1]["error_full"] == full_quota_msg

    out = capsys.readouterr().out
    assert "model gemini-4-hydrogen, limit 20 per day, retry in about 20h 15m" in out
    assert f"Resume with: python -m docmind.evaluate --with-llm --resume {answers_path}" in out


def test_max_requests_caps_run_and_saves_resume_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    questions = _sample_questions()[:4]
    answers_path = tmp_path / "capped_answers.csv"
    calls: list[str] = []

    def fake_pipeline(q_text: str) -> dict:
        calls.append(q_text)
        return {
            "answer": "Ok [1].",
            "refused": False,
            "uncited": False,
            "sources": [{"doc": "A.pdf", "page": 5}],
            "latency_ms": {"retrieval": 5.0, "llm": 45.0, "total": 50.0},
        }

    rows = evaluate.run_answer_eval(
        questions,
        pipeline_fn=fake_pipeline,
        delay_seconds=12.0,
        output_path=answers_path,
        max_requests=2,
        sleep_fn=lambda _: None,
    )

    assert len(calls) == 2
    assert [r["id"] for r in rows] == ["Q1", "Q2"]
    assert len(evaluate.load_answers_csv(answers_path)) == 2
    out = capsys.readouterr().out
    assert "Reached --max-requests=2" in out
    assert f"--resume {answers_path}" in out


def test_resume_refuses_different_llm_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answers_path = tmp_path / "mixed_model_answers.csv"
    evaluate.save_answers_csv(
        [
            {
                "id": "Q1",
                "type": "numeric",
                "question": "What was revenue?",
                "expected_answer": "100 crore",
                "answerable": True,
                "model_answer": "100 crore [1].",
                "refused": False,
                "uncited": False,
                "cited_sources": "A.pdf p.5",
                "latency_retrieval_ms": 5.0,
                "latency_llm_ms": 50.0,
                "latency_total_ms": 55.0,
                "llm_model": "gemini-3.8-flash",
                "error": "",
                "error_full": "",
                "grade": "",
                "notes": "",
            }
        ],
        answers_path,
    )

    with pytest.raises(ValueError, match="Cannot resume"):
        evaluate.validate_resume_models(
            evaluate.load_answers_csv(answers_path),
            "gemini-4-hydrogen",
        )

    # Also verify CLI main() refuses cleanly with exit code 0 (no exception).
    real_save_run = evaluate.save_run
    monkeypatch.setattr(evaluate, "_DEFAULT_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        evaluate,
        "save_run",
        lambda *args, **kwargs: real_save_run(*args, **{**kwargs, "results_dir": tmp_path}),
    )
    monkeypatch.setattr(config, "LLM_API_KEY", "fake-key")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    monkeypatch.setattr(evaluate.store, "load_index", lambda: (None, [], {}))
    monkeypatch.setattr(evaluate, "load_questions", lambda: _sample_questions()[:2])
    monkeypatch.setattr(evaluate.retrieval, "get_search_fn", lambda mode: (lambda q, k=10: []))
    monkeypatch.setattr(
        evaluate,
        "run_retrieval_eval",
        lambda qs, search_fn=None, k=10: [
            {
                "id": q["id"],
                "type": q["type"],
                "doc": q.get("doc") or "",
                "question": q["question"],
                "answerable": bool(q["answerable"]),
                "page_rank": 1,
                "chunk_rank": 1,
                "top1_score": 0.9,
                "top1_doc": "A.pdf",
                "top1_page": 5,
            }
            for q in qs
        ],
    )
    monkeypatch.setattr(
        "sys.argv",
        ["docmind.evaluate", "--with-llm", "--resume", str(answers_path)],
    )

    evaluate.main()
    out = capsys.readouterr().out
    assert "Cannot resume" in out
    assert "gemini-3.8-flash" in out


def test_per_minute_quota_stops_after_two_consecutive_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    questions = _sample_questions()[:4]
    answers_path = tmp_path / "per_min_answers.csv"
    calls: list[str] = []

    def per_min_pipeline(q_text: str) -> dict:
        calls.append(q_text)
        if len(calls) in (1, 2):
            raise generate.QuotaExceededError(
                "Rate limit exceeded. Retry in 20s.",
                model="gemini-4-hydrogen",
                retry_delay_seconds=20.0,
                is_daily=False,
            )
        return {
            "answer": "Ok [1].",
            "refused": False,
            "uncited": False,
            "sources": [{"doc": "A.pdf", "page": 5}],
            "latency_ms": {"retrieval": 5.0, "llm": 45.0, "total": 50.0},
        }

    rows = evaluate.run_answer_eval(
        questions,
        pipeline_fn=per_min_pipeline,
        delay_seconds=12.0,
        output_path=answers_path,
        sleep_fn=lambda _: None,
    )

    assert len(calls) == 2
    assert [r["id"] for r in rows] == ["Q1", "Q2"]
    out = capsys.readouterr().out
    assert "Stopped after 2 consecutive per-minute quota errors." in out


def test_resume_refuses_different_retrieval_mode_and_treats_blank_as_dense(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    old_csv = tmp_path / "old_dense.csv"
    evaluate.save_answers_csv(
        [
            {
                "id": "Q1",
                "type": "numeric",
                "question": "What was revenue?",
                "expected_answer": "100 crore",
                "answerable": True,
                "model_answer": "100 crore [1].",
                "refused": False,
                "uncited": False,
                "cited_sources": "A.pdf p.5",
                "retrieval_mode": "",  # Empty counts as dense.
                "retrieved_chunk_ids": "A::p5::c0",
                "latency_retrieval_ms": 5.0,
                "latency_llm_ms": 50.0,
                "latency_total_ms": 55.0,
                "llm_model": "gemini-4-hydrogen",
                "error": "",
                "error_full": "",
                "grade": "",
                "notes": "",
            }
        ],
        old_csv,
    )

    # Resuming under dense succeeds; resuming under hybrid refuses.
    evaluate.validate_resume_retrieval_mode(evaluate.load_answers_csv(old_csv), "dense")
    with pytest.raises(ValueError, match="retrieval_mode='dense'.*hybrid"):
        evaluate.validate_resume_retrieval_mode(evaluate.load_answers_csv(old_csv), "hybrid")

    # Verify CLI --resume + --retrieval hybrid exits cleanly with a clear message.
    real_save_run = evaluate.save_run
    monkeypatch.setattr(evaluate, "_DEFAULT_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        evaluate,
        "save_run",
        lambda *args, **kwargs: real_save_run(*args, **{**kwargs, "results_dir": tmp_path}),
    )
    monkeypatch.setattr(config, "LLM_API_KEY", "fake-key")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-4-hydrogen")
    monkeypatch.setattr(evaluate.store, "load_index", lambda: (None, [], {}))
    monkeypatch.setattr(evaluate, "load_questions", lambda: _sample_questions()[:1])
    monkeypatch.setattr(evaluate.retrieval, "get_search_fn", lambda mode: (lambda q, k=10: []))
    monkeypatch.setattr(
        evaluate,
        "run_retrieval_eval",
        lambda qs, search_fn=None, k=10: [
            {
                "id": q["id"],
                "type": q["type"],
                "doc": q.get("doc") or "",
                "question": q["question"],
                "answerable": bool(q["answerable"]),
                "page_rank": 1,
                "chunk_rank": 1,
                "top1_score": 0.9,
                "top1_doc": "A.pdf",
                "top1_page": 5,
            }
            for q in qs
        ],
    )
    monkeypatch.setattr(
        "sys.argv",
        ["docmind.evaluate", "--with-llm", "--retrieval", "hybrid", "--resume", str(old_csv)],
    )

    evaluate.main()
    out = capsys.readouterr().out
    assert "Cannot resume" in out
    assert "retrieval_mode='dense'" in out


def test_compare_answers_groups_changed_wording_noise_and_identical(
    tmp_path: Path,
) -> None:
    old_csv = tmp_path / "old_answers.csv"
    new_csv = tmp_path / "new_answers.csv"

    # Q1: old row lacks retrieved_chunk_ids (recovered via dense_search_fn) -> retrieval changed.
    # Q2: same retrieval, different wording -> LLM wording noise.
    # Q3: same retrieval, whitespace/case difference only -> identical.
    evaluate.save_answers_csv(
        [
            {
                "id": "Q1",
                "type": "numeric",
                "question": "What was revenue?",
                "expected_answer": "100 crore",
                "answerable": True,
                "model_answer": "I could not find this in the provided documents.",
                "refused": True,
                "uncited": False,
                "cited_sources": "",
                "retrieval_mode": "",
                "retrieved_chunk_ids": "",
                "error": "",
                "grade": "wrong",
                "notes": "",
            },
            {
                "id": "Q2",
                "type": "prose",
                "question": "How many stores?",
                "expected_answer": "50 stores",
                "answerable": True,
                "model_answer": "The company has 50 stores [1].",
                "refused": False,
                "uncited": False,
                "cited_sources": "A.pdf p.8",
                "retrieval_mode": "dense",
                "retrieved_chunk_ids": "A::p8::c0;A::p8::c1",
                "error": "",
                "grade": "correct",
                "notes": "",
            },
            {
                "id": "Q3",
                "type": "numeric",
                "question": "What was profit?",
                "expected_answer": "20 crore",
                "answerable": True,
                "model_answer": "Profit  was 20 CRORE [1].",
                "refused": False,
                "uncited": False,
                "cited_sources": "B.pdf p.2",
                "retrieval_mode": "dense",
                "retrieved_chunk_ids": "B::p2::c0",
                "error": "",
                "grade": "correct",
                "notes": "",
            },
        ],
        old_csv,
    )
    evaluate.save_answers_csv(
        [
            {
                "id": "Q1",
                "type": "numeric",
                "question": "What was revenue?",
                "expected_answer": "100 crore",
                "answerable": True,
                "model_answer": "Revenue was 100 crore [1].",
                "refused": False,
                "uncited": False,
                "cited_sources": "A.pdf p.5",
                "retrieval_mode": "hybrid",
                "retrieved_chunk_ids": "A::p5::c1;A::p5::c0",
                "error": "",
                "grade": "",
                "notes": "",
            },
            {
                "id": "Q2",
                "type": "prose",
                "question": "How many stores?",
                "expected_answer": "50 stores",
                "answerable": True,
                "model_answer": "There are 50 retail stores in total [1].",
                "refused": False,
                "uncited": False,
                "cited_sources": "A.pdf p.8",
                "retrieval_mode": "hybrid",
                "retrieved_chunk_ids": "A::p8::c0;A::p8::c1",
                "error": "",
                "grade": "",
                "notes": "",
            },
            {
                "id": "Q3",
                "type": "numeric",
                "question": "What was profit?",
                "expected_answer": "20 crore",
                "answerable": True,
                "model_answer": "profit was\n20 crore [1].",
                "refused": False,
                "uncited": False,
                "cited_sources": "B.pdf p.2",
                "retrieval_mode": "hybrid",
                "retrieved_chunk_ids": "B::p2::c0",
                "error": "",
                "grade": "",
                "notes": "",
            },
        ],
        new_csv,
    )

    dense_calls: list[str] = []

    def fake_dense_search(question: str, k: int = 5) -> list[dict]:
        dense_calls.append(question)
        return [{"chunk_id": "A::p1::c0"}, {"chunk_id": "A::p5::c0"}]

    report = evaluate.compare_answers(old_csv, new_csv, dense_search_fn=fake_dense_search)

    assert dense_calls == ["What was revenue?"]
    assert "(a) Retrieval CHANGED (1):" in report
    assert "Q1: What was revenue?" in report
    assert "old grade=wrong" in report
    assert "gained_chunks=['A::p5::c1'] | lost_chunks=['A::p1::c0']" in report
    assert "RE-GRADE THESE: Q1" in report
    assert "(b) LLM wording noise (same retrieval, different text) (1):" in report
    assert "  Q2" in report
    assert "(c) Identical: 1" in report


def test_save_run_and_answer_rows_record_retrieval_mode_and_chunk_ids(
    tmp_path: Path,
) -> None:
    questions = _sample_questions()[:1]
    r_rows = [
        {
            "id": "Q1",
            "type": "numeric",
            "doc": "A.pdf",
            "question": "What was revenue?",
            "answerable": True,
            "page_rank": 1,
            "chunk_rank": 1,
            "top1_score": 0.9,
            "top1_doc": "A.pdf",
            "top1_page": 5,
        }
    ]
    r_summary = evaluate.summarize_retrieval(r_rows)
    a_rows = evaluate.run_answer_eval(
        questions,
        pipeline_fn=lambda q: {
            "answer": "100 crore [1].",
            "refused": False,
            "uncited": False,
            "sources": [{"doc": "A.pdf", "page": 5}],
            "retrieval_mode": "hybrid",
            "retrieved_chunk_ids": ["A::p5::c0", "A::p5::c1"],
            "latency_ms": {"retrieval": 5.0, "llm": 50.0, "total": 55.0},
        },
        delay_seconds=0,
        retrieval_mode="hybrid",
    )
    saved = evaluate.save_run(
        r_rows,
        r_summary,
        answer_rows=a_rows,
        answer_summary=evaluate.summarize_answers(a_rows),
        results_dir=tmp_path,
        timestamp="20261219-120000",
        retrieval_mode="hybrid",
    )

    loaded = evaluate.load_answers_csv(saved["answers_csv"])
    assert loaded[0]["retrieval_mode"] == "hybrid"
    assert loaded[0]["retrieved_chunk_ids"] == "A::p5::c0;A::p5::c1"
    summary_json = json.loads(saved["summary_json"].read_text(encoding="utf-8"))
    assert summary_json["config"]["RETRIEVAL_MODE"] == "hybrid"
