"""Evaluation harness for DocMind retrieval, grounded generation, and human grading."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Callable

from docmind import config, pipeline, store

_DEFAULT_QUESTIONS_PATH = config.PROJECT_ROOT / "eval" / "questions.json"
_DEFAULT_RESULTS_DIR = config.PROJECT_ROOT / "eval" / "results"
_VALID_GRADES = ("correct", "partial", "wrong", "hallucinated")


def load_questions(path: str | Path = _DEFAULT_QUESTIONS_PATH) -> list[dict]:
    """Load evaluation questions from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize_text(text: str) -> str:
    """Collapse all whitespace runs into single spaces for resilient regex matching."""
    return re.sub(r"\s+", " ", text).strip()


def page_hit_rank(results: list[dict], q: dict) -> int | None:
    """Return 1-based rank of the first chunk matching q's doc and acceptable_pages."""
    target_doc = q.get("doc")
    acceptable = set(q.get("acceptable_pages") or [])
    if not q.get("answerable", True) or not target_doc or not acceptable:
        return None

    for idx, chunk in enumerate(results, start=1):
        if chunk.get("doc") == target_doc and chunk.get("page") in acceptable:
            return idx
    return None


def chunk_hit_rank(results: list[dict], q: dict) -> int | None:
    """Return 1-based rank of the first chunk whose normalized text matches evidence_regex."""
    pattern = q.get("evidence_regex")
    if not q.get("answerable", True) or not pattern:
        return None

    compiled = re.compile(pattern)
    for idx, chunk in enumerate(results, start=1):
        if compiled.search(normalize_text(chunk.get("text", ""))):
            return idx
    return None


def hit_rate_at_k(ranks: list[int | None], k: int) -> float:
    """Fraction of answerable ranks that are non-None and <= k."""
    if not ranks:
        return 0.0
    hits = sum(1 for r in ranks if r is not None and r <= k)
    return hits / len(ranks)


def mrr(ranks: list[int | None], cutoff: int = 10) -> float:
    """Mean reciprocal rank up to cutoff (missing or > cutoff scores 0)."""
    if not ranks:
        return 0.0
    total = sum(
        (1.0 / r) if (r is not None and r <= cutoff) else 0.0
        for r in ranks
    )
    return total / len(ranks)


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile (0-100) using linear interpolation (R-7 / NumPy default)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])

    # Linear interpolation between adjacent sorted ranks matches NumPy's default method.
    pos = (p / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def run_retrieval_eval(
    questions: list[dict],
    search_fn: Callable[..., list[dict]] = store.search,
    k: int = 10,
) -> list[dict]:
    """Run retrieval once per question and record page/chunk hit ranks and top-1 score."""
    rows: list[dict] = []
    for q in questions:
        results = search_fn(q["question"], k=k)
        top1_score = float(results[0]["score"]) if results else None
        is_answerable = bool(q["answerable"])

        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "doc": q.get("doc") or "",
                "question": q["question"],
                "answerable": is_answerable,
                "page_rank": page_hit_rank(results, q) if is_answerable else None,
                "chunk_rank": chunk_hit_rank(results, q) if is_answerable else None,
                "top1_score": top1_score,
                "top1_doc": results[0]["doc"] if results else "",
                "top1_page": results[0]["page"] if results else None,
            }
        )
    return rows


def summarize_retrieval(rows: list[dict]) -> dict:
    """Aggregate hit@k, MRR, type/company breakdowns, misses, and top-1 score stats."""
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    page_ranks = [r["page_rank"] for r in answerable]
    chunk_ranks = [r["chunk_rank"] for r in answerable]
    cutoffs = (1, 3, 5, 10)

    by_type_groups: dict[str, list[dict]] = defaultdict(list)
    by_company_groups: dict[str, list[dict]] = defaultdict(list)
    for r in answerable:
        by_type_groups[r["type"]].append(r)
        if r.get("doc"):
            by_company_groups[r["doc"]].append(r)

    by_type = {
        q_type: {
            "count": len(group),
            "page_hit_at_5": hit_rate_at_k([g["page_rank"] for g in group], 5),
            "chunk_hit_at_5": hit_rate_at_k([g["chunk_rank"] for g in group], 5),
        }
        for q_type, group in by_type_groups.items()
    }

    by_company = {
        doc_name: {
            "count": len(group),
            "page_hit_at_5": hit_rate_at_k([g["page_rank"] for g in group], 5),
            "chunk_hit_at_5": hit_rate_at_k([g["chunk_rank"] for g in group], 5),
        }
        for doc_name, group in by_company_groups.items()
    }

    missed_at_5 = [
        r["id"]
        for r in answerable
        if r["page_rank"] is None or r["page_rank"] > 5
    ]

    ans_scores = [r["top1_score"] for r in answerable if r["top1_score"] is not None]
    unans_scores = [r["top1_score"] for r in unanswerable if r["top1_score"] is not None]

    return {
        "total_questions": len(rows),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "page": {
            **{f"hit_at_{k}": hit_rate_at_k(page_ranks, k) for k in cutoffs},
            "mrr": mrr(page_ranks, cutoff=10),
        },
        "chunk": {
            **{f"hit_at_{k}": hit_rate_at_k(chunk_ranks, k) for k in cutoffs},
            "mrr": mrr(chunk_ranks, cutoff=10),
        },
        "hit_at_5_by_type": by_type,
        "hit_at_5_by_company": by_company,
        "missed_at_5_ids": missed_at_5,
        "mean_top1_score_answerable": (
            sum(ans_scores) / len(ans_scores) if ans_scores else None
        ),
        "mean_top1_score_unanswerable": (
            sum(unans_scores) / len(unans_scores) if unans_scores else None
        ),
    }


def run_answer_eval(
    questions: list[dict],
    pipeline_fn: Callable[[str], dict] = pipeline.answer_question,
    delay_seconds: float = 2.0,
    on_row: Callable[[dict, list[dict]], None] | None = None,
) -> list[dict]:
    """Run the full QA pipeline per question, isolating errors and pacing API calls."""
    rows: list[dict] = []
    for idx, q in enumerate(questions):
        try:
            res = pipeline_fn(q["question"])
            lat = res["latency_ms"]
            cited = "; ".join(
                f"{src['doc']} p.{src['page']}" for src in res.get("sources", [])
            )
            row = {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "expected_answer": q.get("expected_answer", ""),
                "answerable": bool(q["answerable"]),
                "model_answer": res["answer"],
                "refused": bool(res["refused"]),
                "uncited": bool(res["uncited"]),
                "cited_sources": cited,
                "latency_retrieval_ms": lat["retrieval"],
                "latency_llm_ms": lat["llm"],
                "latency_total_ms": lat["total"],
                "error": "",
            }
        except Exception as exc:
            # Record failures per row instead of aborting the whole evaluation batch.
            row = {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "expected_answer": q.get("expected_answer", ""),
                "answerable": bool(q["answerable"]),
                "model_answer": "",
                "refused": False,
                "uncited": False,
                "cited_sources": "",
                "latency_retrieval_ms": None,
                "latency_llm_ms": None,
                "latency_total_ms": None,
                "error": str(exc),
            }

        rows.append(row)
        if on_row is not None:
            on_row(row, rows)

        if idx < len(questions) - 1 and delay_seconds > 0:
            time.sleep(delay_seconds)

    return rows


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def summarize_answers(rows: list[dict]) -> dict:
    """Compute refusal accuracy, false refusal rate, uncited count, latencies, and errors."""
    error_rows = [r for r in rows if r.get("error")]
    valid_rows = [r for r in rows if not r.get("error")]

    unanswerable = [r for r in valid_rows if not _as_bool(r["answerable"])]
    answerable = [r for r in valid_rows if _as_bool(r["answerable"])]

    refusal_accuracy = (
        sum(1 for r in unanswerable if _as_bool(r["refused"])) / len(unanswerable)
        if unanswerable
        else 0.0
    )
    false_refusal_rate = (
        sum(1 for r in answerable if _as_bool(r["refused"])) / len(answerable)
        if answerable
        else 0.0
    )
    uncited_count = sum(1 for r in valid_rows if _as_bool(r["uncited"]))

    ret_lats = [float(r["latency_retrieval_ms"]) for r in valid_rows]
    llm_lats = [float(r["latency_llm_ms"]) for r in valid_rows]
    tot_lats = [float(r["latency_total_ms"]) for r in valid_rows]

    return {
        "total_rows": len(rows),
        "error_count": len(error_rows),
        "refusal_accuracy": refusal_accuracy,
        "false_refusal_rate": false_refusal_rate,
        "uncited_count": uncited_count,
        "latency_ms": {
            "retrieval": {
                "median": percentile(ret_lats, 50),
                "p95": percentile(ret_lats, 95),
            },
            "llm": {
                "median": percentile(llm_lats, 50),
                "p95": percentile(llm_lats, 95),
            },
            "total": {
                "median": percentile(tot_lats, 50),
                "p95": percentile(tot_lats, 95),
            },
        },
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


_RETRIEVAL_FIELDS = [
    "id",
    "type",
    "doc",
    "question",
    "answerable",
    "page_rank",
    "chunk_rank",
    "top1_score",
    "top1_doc",
    "top1_page",
]

_ANSWER_FIELDS = [
    "id",
    "type",
    "question",
    "expected_answer",
    "answerable",
    "model_answer",
    "refused",
    "uncited",
    "cited_sources",
    "latency_retrieval_ms",
    "latency_llm_ms",
    "latency_total_ms",
    "error",
    "grade",
    "notes",
]


def save_answers_csv(answer_rows: list[dict], csv_path: str | Path) -> Path:
    """Write answer evaluation rows with empty grade and notes columns for human review."""
    path = Path(csv_path)
    rows_with_blank_review = [
        {**row, "grade": row.get("grade", ""), "notes": row.get("notes", "")}
        for row in answer_rows
    ]
    _write_csv(path, _ANSWER_FIELDS, rows_with_blank_review)
    return path


def save_run(
    retrieval_rows: list[dict],
    retrieval_summary: dict,
    answer_rows: list[dict] | None = None,
    answer_summary: dict | None = None,
    results_dir: str | Path = _DEFAULT_RESULTS_DIR,
    timestamp: str | None = None,
) -> dict[str, Path]:
    """Save retrieval CSV, optional answers CSV, and summary JSON (without secrets)."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")

    retrieval_path = out_dir / f"{stamp}_retrieval.csv"
    _write_csv(retrieval_path, _RETRIEVAL_FIELDS, retrieval_rows)
    saved: dict[str, Path] = {"retrieval_csv": retrieval_path}

    if answer_rows is not None:
        answers_path = out_dir / f"{stamp}_answers.csv"
        save_answers_csv(answer_rows, answers_path)
        saved["answers_csv"] = answers_path

    # Explicitly whitelist safe settings so LLM_API_KEY can never be written to disk.
    summary_payload = {
        "date": datetime.now(timezone.utc).isoformat(),
        "num_questions": len(retrieval_rows),
        "config": {
            "CHUNK_SIZE": config.CHUNK_SIZE,
            "CHUNK_OVERLAP": config.CHUNK_OVERLAP,
            "TOP_K": config.TOP_K,
            "EMBEDDING_MODEL": config.EMBEDDING_MODEL,
            "USE_COMPANY_PREFIX": config.USE_COMPANY_PREFIX,
            "LLM_MODEL": config.LLM_MODEL,
        },
        "retrieval": retrieval_summary,
    }
    if answer_summary is not None:
        summary_payload["answers"] = answer_summary

    summary_path = out_dir / f"{stamp}_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    saved["summary_json"] = summary_path
    return saved


def _grade_breakdown(rows: list[dict]) -> dict:
    counts = {grade: 0 for grade in _VALID_GRADES}
    for row in rows:
        counts[row["grade"].strip().lower()] += 1
    total = len(rows)
    percentages = {
        grade: (counts[grade] / total * 100.0 if total else 0.0)
        for grade in _VALID_GRADES
    }
    return {"total": total, "counts": counts, "percentages": percentages}


def score_graded(csv_path: str | Path) -> dict:
    """Validate and summarize a human-graded _answers.csv file."""
    path = Path(csv_path)
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    missing_ids: list[str] = []
    graded_rows: list[dict] = []

    for idx, row in enumerate(rows, start=1):
        row_id = row.get("id") or f"row {idx}"
        grade = (row.get("grade") or "").strip().lower()
        if not grade:
            missing_ids.append(row_id)
            continue
        if grade not in _VALID_GRADES:
            raise ValueError(
                f"Unknown grade {grade!r} on {row_id}. "
                f"Expected one of: {', '.join(_VALID_GRADES)}."
            )
        graded_rows.append(row)

    if missing_ids:
        print(f"Rows missing a grade ({len(missing_ids)}): {', '.join(missing_ids)}")

    numeric_rows = [r for r in graded_rows if (r.get("type") or "").strip() == "numeric"]
    other_rows = [r for r in graded_rows if (r.get("type") or "").strip() != "numeric"]

    report = {
        "overall": _grade_breakdown(graded_rows),
        "numeric": _grade_breakdown(numeric_rows),
        "non_numeric": _grade_breakdown(other_rows),
        "missing_ids": missing_ids,
    }

    for label, key in (
        ("Overall", "overall"),
        ("Numeric questions", "numeric"),
        ("Non-numeric questions", "non_numeric"),
    ):
        section = report[key]
        print(f"\n{label} (n={section['total']}):")
        for grade in _VALID_GRADES:
            cnt = section["counts"][grade]
            pct = section["percentages"][grade]
            print(f"  {grade:<13}: {cnt:>3} ({pct:5.1f}%)")

    return report


def _print_retrieval_summary(summary: dict) -> None:
    print("=" * 72)
    print(
        f"RETRIEVAL SUMMARY ({summary['answerable_count']} answerable, "
        f"{summary['unanswerable_count']} unanswerable)"
    )
    print("=" * 72)
    print(f"{'Metric':<12} {'Page Def':>12} {'Chunk Def':>12}")
    print("-" * 38)
    for label, key in (
        ("Hit@1", "hit_at_1"),
        ("Hit@3", "hit_at_3"),
        ("Hit@5", "hit_at_5"),
        ("Hit@10", "hit_at_10"),
        ("MRR@10", "mrr"),
    ):
        p_val = summary["page"][key]
        c_val = summary["chunk"][key]
        print(f"{label:<12} {p_val:>11.1%} {c_val:>11.1%}" if key != "mrr" else f"{label:<12} {p_val:>12.3f} {c_val:>12.3f}")

    print("\nHit@5 by Question Type:")
    for q_type, stats in summary["hit_at_5_by_type"].items():
        print(
            f"  {q_type:<12} (n={stats['count']:>2}): "
            f"page={stats['page_hit_at_5']:.1%}, chunk={stats['chunk_hit_at_5']:.1%}"
        )

    print("\nHit@5 by Company:")
    for doc_name, stats in summary["hit_at_5_by_company"].items():
        print(
            f"  {doc_name:<30} (n={stats['count']:>2}): "
            f"page={stats['page_hit_at_5']:.1%}, chunk={stats['chunk_hit_at_5']:.1%}"
        )

    missed = summary["missed_at_5_ids"]
    print(f"\nMissed at k=5 (page def): {missed if missed else 'None'}")

    ans_s = summary["mean_top1_score_answerable"]
    unans_s = summary["mean_top1_score_unanswerable"]
    print(
        f"Mean top-1 score -> answerable: {ans_s:.4f}"
        if ans_s is not None
        else "Mean top-1 score -> answerable: N/A"
    )
    print(
        f"Mean top-1 score -> unanswerable: {unans_s:.4f}"
        if unans_s is not None
        else "Mean top-1 score -> unanswerable: N/A"
    )


def _print_answer_summary(summary: dict) -> None:
    print("\n" + "=" * 72)
    print(f"ANSWER SUMMARY (rows={summary['total_rows']}, errors={summary['error_count']})")
    print("=" * 72)
    print(f"Refusal accuracy (unanswerable): {summary['refusal_accuracy']:.1%}")
    print(f"False refusal rate (answerable): {summary['false_refusal_rate']:.1%}")
    print(f"Uncited non-refusal answers    : {summary['uncited_count']}")
    for stage in ("retrieval", "llm", "total"):
        stats = summary["latency_ms"][stage]
        print(
            f"Latency {stage:<9} (ms): median={stats['median']:.1f}, p95={stats['p95']:.1f}"
        )


def format_miss_analysis(
    questions: list[dict],
    search_fn: Callable[..., list[dict]] = store.search,
    k: int = 10,
) -> str:
    """Format a diagnostic report of top-5 retrieval misses and a score-sorted table."""
    fetch_k = max(k, 10)
    miss_blocks: list[str] = []
    table_rows: list[dict] = []

    for q in questions:
        results = search_fn(q["question"], k=fetch_k)
        is_answerable = bool(q["answerable"])
        top1_score = float(results[0]["score"]) if results else None
        best_rank = page_hit_rank(results[:10], q) if is_answerable else None
        hit_top5 = best_rank is not None and best_rank <= 5

        table_rows.append(
            {
                "id": q["id"],
                "answerable": "Y" if is_answerable else "N",
                "top1_score": top1_score,
                "hit_top5": "-" if not is_answerable else ("Y" if hit_top5 else "N"),
            }
        )

        if not is_answerable or hit_top5:
            continue

        acceptable = set(q.get("acceptable_pages") or [])
        pattern = q.get("evidence_regex")
        compiled = re.compile(pattern) if pattern else None

        lines = [
            "=" * 80,
            f"ID: {q['id']} | Type: {q['type']}",
            f"Question: {q['question']}",
            f"Expected Answer: {q.get('expected_answer', '')}",
            f"Target Doc: {q.get('doc')} | Acceptable Pages: {sorted(acceptable)}",
            "Top 5 Retrieved Chunks:",
        ]

        for rank, chunk in enumerate(results[:5], start=1):
            norm_text = normalize_text(chunk.get("text", ""))
            page_ok = (
                "YES"
                if chunk.get("doc") == q.get("doc") and chunk.get("page") in acceptable
                else "NO"
            )
            regex_ok = "YES" if (compiled and compiled.search(norm_text)) else "NO"
            lines.append(
                f"  #{rank} | {chunk.get('doc')} p.{chunk.get('page')} | "
                f"score={float(chunk.get('score', 0.0)):.4f} | "
                f"page_ok={page_ok} | regex_ok={regex_ok}"
            )
            lines.append(f"      {norm_text[:160]}")

        best_label = f"rank {best_rank}" if best_rank is not None else "not in top 10"
        lines.append(f"Best page-hit rank within top 10: {best_label}")
        miss_blocks.append("\n".join(lines))

    # Sort all questions by top-1 similarity descending to inspect score separation.
    table_rows.sort(
        key=lambda r: r["top1_score"] if r["top1_score"] is not None else float("-inf"),
        reverse=True,
    )
    table_lines = [
        "=" * 80,
        f"ALL QUESTIONS SORTED BY TOP-1 SCORE (n={len(table_rows)})",
        "-" * 80,
        f"{'ID':<6} {'Ans':>4} {'Top-1 Score':>13} {'Hit@5':>7}",
        "-" * 34,
    ]
    for row in table_rows:
        score_str = f"{row['top1_score']:.4f}" if row["top1_score"] is not None else "N/A"
        table_lines.append(
            f"{row['id']:<6} {row['answerable']:>4} {score_str:>13} {row['hit_top5']:>7}"
        )

    sections = miss_blocks if miss_blocks else ["No answerable questions missed in top 5."]
    return "\n".join(sections + ["", "\n".join(table_lines)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocMind retrieval and answers.")
    parser.add_argument("--with-llm", action="store_true", help="Also evaluate LLM answers.")
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to wait between LLM calls (default: 2).",
    )
    parser.add_argument(
        "--score",
        type=str,
        default=None,
        help="Path to a graded _answers.csv file to score.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of chunks to retrieve per question (default: 10).",
    )
    parser.add_argument(
        "--show-misses",
        action="store_true",
        help="Print detailed top-5 misses and score-sorted table without saving files.",
    )
    args = parser.parse_args()

    if args.score:
        score_graded(args.score)
        return

    try:
        store.load_index()
    except FileNotFoundError:
        print("Run python -m docmind.store first")
        return

    questions = load_questions()
    if args.show_misses:
        print(format_miss_analysis(questions, k=args.k))
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    retrieval_rows = run_retrieval_eval(questions, k=args.k)
    retrieval_summary = summarize_retrieval(retrieval_rows)
    _print_retrieval_summary(retrieval_summary)

    answer_rows = None
    answer_summary = None
    if args.with_llm:
        try:
            config.require_api_key()
            config.require_llm_model()
        except RuntimeError as exc:
            print(exc)
            save_run(retrieval_rows, retrieval_summary, timestamp=stamp)
            return

        answers_csv_path = _DEFAULT_RESULTS_DIR / f"{stamp}_answers.csv"
        # Flush after every question so quota or network failures keep finished rows.
        answer_rows = run_answer_eval(
            questions,
            delay_seconds=args.delay,
            on_row=lambda _row, all_rows: save_answers_csv(all_rows, answers_csv_path),
        )
        answer_summary = summarize_answers(answer_rows)
        _print_answer_summary(answer_summary)

    saved = save_run(
        retrieval_rows,
        retrieval_summary,
        answer_rows=answer_rows,
        answer_summary=answer_summary,
        timestamp=stamp,
    )
    print("\nSaved evaluation artifacts:")
    for key, path in saved.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
