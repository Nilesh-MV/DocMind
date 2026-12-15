"""Offline unit tests for retrieval and answer evaluation metrics."""

import json
from pathlib import Path

import pytest

from docmind import config, evaluate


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
