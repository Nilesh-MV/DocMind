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

from docmind import config, generate, pipeline, retrieval, store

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


def _is_finished_row(row: dict | None) -> bool:
    """Return True when an existing answer row succeeded (empty error fields)."""
    return (
        row is not None
        and not str(row.get("error") or "").strip()
        and not str(row.get("error_full") or "").strip()
    )


def validate_resume_models(resume_rows: list[dict], current_model: str) -> None:
    """Refuse resuming when any finished row used a different LLM model."""
    for idx, row in enumerate(resume_rows, start=1):
        if not _is_finished_row(row):
            continue
        row_model = str(row.get("llm_model") or "").strip()
        if row_model != current_model:
            row_id = row.get("id") or f"row {idx}"
            raise ValueError(
                f"Cannot resume: {row_id} used llm_model={row_model or '(missing)'!r}, "
                f"but current LLM_MODEL is {current_model!r}. Start a new run instead."
            )


def validate_resume_retrieval_mode(
    resume_rows: list[dict],
    current_mode: str,
) -> None:
    """Refuse resuming when any finished row used a different retrieval mode."""
    normalized_current = config.validate_retrieval_mode(current_mode)
    for idx, row in enumerate(resume_rows, start=1):
        if not _is_finished_row(row):
            continue
        raw_mode = str(row.get("retrieval_mode") or "").strip().lower()
        # Blank or missing retrieval_mode in pre-Step-11 CSVs counts as dense.
        row_mode = raw_mode if raw_mode else "dense"
        if row_mode != normalized_current:
            row_id = row.get("id") or f"row {idx}"
            raise ValueError(
                f"Cannot resume: {row_id} used retrieval_mode={row_mode!r}, "
                f"but current retrieval mode is {normalized_current!r}. Start a new run instead."
            )


def _format_retry_hm(delay_seconds: float | None) -> str:
    """Format seconds into 'Hh Mm' for human-readable quota summaries."""
    if delay_seconds is None:
        return "unknown"
    total_minutes = round(delay_seconds / 60.0)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours}h {minutes}m"


def _print_final_line(rows: list[dict], model_name: str | None) -> None:
    """Print one concise end-of-run tally of answered, refused, errors, and model."""
    valid = [
        r
        for r in rows
        if not str(r.get("error") or "").strip() and not str(r.get("error_full") or "").strip()
    ]
    answered = sum(1 for r in valid if not _as_bool(r["refused"]))
    refused = sum(1 for r in valid if _as_bool(r["refused"]))
    errors_count = len(rows) - len(valid)
    print(
        f"Final: answered={answered}, refused={refused}, errors={errors_count}, "
        f"model={model_name or 'unknown'}",
        flush=True,
    )


def load_answers_csv(csv_path: str | Path) -> list[dict]:
    """Load previously saved answer rows from an _answers.csv file."""
    path = Path(csv_path)
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _merge_ordered_rows(
    questions: list[dict],
    current_by_id: dict[str, dict],
    existing_by_id: dict[str, dict],
) -> list[dict]:
    """Combine updated rows and prior CSV rows in canonical question order."""
    ordered: list[dict] = []
    for q in questions:
        qid = q["id"]
        if qid in current_by_id:
            ordered.append(current_by_id[qid])
        elif qid in existing_by_id:
            ordered.append(existing_by_id[qid])
    return ordered


def _build_answer_row(
    q: dict,
    res: dict,
    prior: dict | None = None,
    retrieval_mode: str | None = None,
) -> dict:
    """Build a single answer-evaluation row dict, preserving any existing review fields."""
    lat = res["latency_ms"]
    cited = "; ".join(
        f"{src['doc']} p.{src['page']}" for src in res.get("sources", [])
    )
    chunk_ids = res.get("retrieved_chunk_ids")
    if chunk_ids is None:
        chunk_ids = [
            c.get("chunk_id", "")
            for c in res.get("retrieved", [])
            if c.get("chunk_id")
        ]
    mode = res.get("retrieval_mode") or retrieval_mode or config.RETRIEVAL_MODE
    return {
        "id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "expected_answer": q.get("expected_answer", ""),
        "answerable": bool(q["answerable"]),
        "model_answer": res["answer"],
        "refused": bool(res["refused"]),
        "uncited": bool(res["uncited"]),
        "cited_sources": cited,
        "retrieval_mode": mode,
        "retrieved_chunk_ids": ";".join(chunk_ids),
        "latency_retrieval_ms": lat["retrieval"],
        "latency_llm_ms": lat["llm"],
        "latency_total_ms": lat["total"],
        "llm_model": config.LLM_MODEL or "",
        "error": "",
        "error_full": "",
        "grade": (prior or {}).get("grade", ""),
        "notes": (prior or {}).get("notes", ""),
    }


def _build_error_row(
    q: dict,
    exc: Exception,
    prior: dict | None = None,
    retrieval_mode: str | None = None,
) -> dict:
    """Build an error row dict when a single question fails, saving full error text."""
    full_err = str(exc)
    short_err = full_err.splitlines()[0] if full_err else type(exc).__name__
    return {
        "id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "expected_answer": q.get("expected_answer", ""),
        "answerable": bool(q["answerable"]),
        "model_answer": "",
        "refused": False,
        "uncited": False,
        "cited_sources": "",
        "retrieval_mode": retrieval_mode or config.RETRIEVAL_MODE,
        "retrieved_chunk_ids": "",
        "latency_retrieval_ms": None,
        "latency_llm_ms": None,
        "latency_total_ms": None,
        "llm_model": config.LLM_MODEL or "",
        "error": short_err,
        "error_full": full_err,
        "grade": (prior or {}).get("grade", ""),
        "notes": (prior or {}).get("notes", ""),
    }


def _flush_progress(
    ordered: list[dict],
    out_path: Path | None,
    on_row: Callable[[dict, list[dict]], None] | None,
    last_row: dict | None = None,
) -> None:
    if out_path is not None:
        save_answers_csv(ordered, out_path)
    if on_row is not None and last_row is not None:
        on_row(last_row, ordered)


def _run_answer_loop(
    questions: list[dict],
    pipeline_fn: Callable[[str], dict] = pipeline.answer_question,
    delay_seconds: float = 12.0,
    on_row: Callable[[dict, list[dict]], None] | None = None,
    output_path: str | Path | None = None,
    resume_rows: list[dict] | None = None,
    max_requests: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    retrieval_mode: str | None = None,
) -> tuple[list[dict], bool]:
    """Run the QA pipeline per question with quota stops, max-requests cap, and Ctrl+C resume."""
    total = len(questions)
    existing_by_id: dict[str, dict] = {
        row["id"]: row for row in (resume_rows or []) if row.get("id")
    }
    current_by_id: dict[str, dict] = {}
    out_path = Path(output_path) if output_path is not None else None
    target_label = str(out_path) if out_path is not None else "<answers.csv>"
    requests_made = 0
    consecutive_per_min = 0

    for idx, q in enumerate(questions, start=1):
        qid = q["id"]
        prior = existing_by_id.get(qid)
        if _is_finished_row(prior):
            current_by_id[qid] = prior  # Preserve finished row including grade/notes.
            continue

        if max_requests is not None and requests_made >= max_requests:
            ordered = _merge_ordered_rows(questions, current_by_id, existing_by_id)
            _flush_progress(ordered, out_path, on_row)
            print(
                f"\nReached --max-requests={max_requests}. "
                f"Resume with: python -m docmind.evaluate --with-llm --resume {target_label}",
                flush=True,
            )
            _print_final_line(ordered, config.LLM_MODEL)
            return ordered, True

        try:
            print(f"{qid} ...", flush=True)
            requests_made += 1
            try:
                res = pipeline_fn(q["question"])
                row = _build_answer_row(
                    q, res, prior=prior, retrieval_mode=retrieval_mode
                )
                consecutive_per_min = 0
                total_s = float(row["latency_total_ms"]) / 1000.0
                refused_str = "yes" if row["refused"] else "no"
                uncited_str = "yes" if row["uncited"] else "no"
                print(
                    f"[{idx}/{total}] {qid} | {total_s:.1f} s | "
                    f"refused={refused_str} | uncited={uncited_str}",
                    flush=True,
                )
            except KeyboardInterrupt:
                raise
            except generate.QuotaExceededError as exc:
                row = _build_error_row(
                    q, exc, prior=prior, retrieval_mode=retrieval_mode
                )
                current_by_id[qid] = row
                ordered = _merge_ordered_rows(questions, current_by_id, existing_by_id)
                _flush_progress(ordered, out_path, on_row, last_row=row)

                if exc.is_daily:
                    model_str = exc.model or config.LLM_MODEL or "unknown"
                    limit_str = exc.limit if exc.limit is not None else "unknown"
                    retry_hm = _format_retry_hm(exc.retry_delay_seconds)
                    print(f"[{idx}/{total}] {qid} | DAILY QUOTA EXCEEDED", flush=True)
                    print(str(exc), flush=True)
                    print(
                        f"Quota summary: model {model_str}, limit {limit_str} per day, "
                        f"retry in about {retry_hm}",
                        flush=True,
                    )
                    print(
                        f"Resume with: python -m docmind.evaluate --with-llm --resume {target_label}",
                        flush=True,
                    )
                    _print_final_line(ordered, config.LLM_MODEL)
                    return ordered, True

                consecutive_per_min += 1
                print(f"[{idx}/{total}] {qid} | QUOTA ERROR: {row['error'][:120]}", flush=True)
                if consecutive_per_min >= 2:
                    print(str(exc), flush=True)
                    print(
                        "Stopped after 2 consecutive per-minute quota errors.\n"
                        f"Resume with: python -m docmind.evaluate --with-llm --resume {target_label}",
                        flush=True,
                    )
                    _print_final_line(ordered, config.LLM_MODEL)
                    return ordered, True
            except Exception as exc:
                # Record non-quota failures per row instead of aborting the batch.
                consecutive_per_min = 0
                row = _build_error_row(
                    q, exc, prior=prior, retrieval_mode=retrieval_mode
                )
                print(f"[{idx}/{total}] {qid} | ERROR: {row['error'][:120]}", flush=True)

            current_by_id[qid] = row
            ordered = _merge_ordered_rows(questions, current_by_id, existing_by_id)
            _flush_progress(ordered, out_path, on_row, last_row=row)

            # Sleep inside the KeyboardInterrupt guard so Ctrl+C between calls saves cleanly.
            has_remaining = any(
                not _is_finished_row(existing_by_id.get(nq["id"]))
                for nq in questions[idx:]
            )
            if has_remaining and delay_seconds > 0:
                if max_requests is not None and requests_made >= max_requests:
                    print(
                        f"\nReached --max-requests={max_requests}. "
                        f"Resume with: python -m docmind.evaluate --with-llm --resume {target_label}",
                        flush=True,
                    )
                    _print_final_line(ordered, config.LLM_MODEL)
                    return ordered, True
                sleep_fn(delay_seconds)
        except KeyboardInterrupt:
            ordered = _merge_ordered_rows(questions, current_by_id, existing_by_id)
            _flush_progress(ordered, out_path, on_row, last_row=(ordered[-1] if ordered else None))

            done_count = sum(1 for r in ordered if _is_finished_row(r))
            if out_path is not None:
                print(f"\nSaved partial answers to: {out_path}", flush=True)
            print(
                f"Interrupted after {done_count} of {total} questions.\n"
                f"Resume with: python -m docmind.evaluate --with-llm --resume {target_label}",
                flush=True,
            )
            _print_final_line(ordered, config.LLM_MODEL)
            return ordered, True

    return _merge_ordered_rows(questions, current_by_id, existing_by_id), False


def run_answer_eval(
    questions: list[dict],
    pipeline_fn: Callable[[str], dict] = pipeline.answer_question,
    delay_seconds: float = 12.0,
    on_row: Callable[[dict, list[dict]], None] | None = None,
    output_path: str | Path | None = None,
    resume_rows: list[dict] | None = None,
    max_requests: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    retrieval_mode: str | None = None,
) -> list[dict]:
    """Run the QA pipeline per question with quota safety, progress, and resume support."""
    rows, _ = _run_answer_loop(
        questions,
        pipeline_fn=pipeline_fn,
        delay_seconds=delay_seconds,
        on_row=on_row,
        output_path=output_path,
        resume_rows=resume_rows,
        max_requests=max_requests,
        sleep_fn=sleep_fn,
        retrieval_mode=retrieval_mode,
    )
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
    "retrieval_mode",
    "retrieved_chunk_ids",
    "latency_retrieval_ms",
    "latency_llm_ms",
    "latency_total_ms",
    "llm_model",
    "error",
    "error_full",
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
    answers_path: str | Path | None = None,
    retrieval_mode: str | None = None,
) -> dict[str, Path]:
    """Save retrieval CSV, optional answers CSV, and summary JSON (without secrets)."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")

    retrieval_path = out_dir / f"{stamp}_retrieval.csv"
    _write_csv(retrieval_path, _RETRIEVAL_FIELDS, retrieval_rows)
    saved: dict[str, Path] = {"retrieval_csv": retrieval_path}

    if answer_rows is not None:
        target_answers = (
            Path(answers_path) if answers_path is not None else out_dir / f"{stamp}_answers.csv"
        )
        save_answers_csv(answer_rows, target_answers)
        saved["answers_csv"] = target_answers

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
            "RETRIEVAL_MODE": retrieval_mode or config.RETRIEVAL_MODE,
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


def _parse_chunk_ids(raw: object, limit: int = 5) -> list[str]:
    """Parse semicolon-separated chunk IDs from an answers CSV column."""
    return [cid.strip() for cid in str(raw or "").split(";") if cid.strip()][:limit]


def _norm_answer_text(text: object) -> str:
    """Normalize whitespace and case so wording-only diffs can be detected."""
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def compare_answers(
    old_csv_path: str | Path,
    new_csv_path: str | Path,
    dense_search_fn: Callable[..., list[dict]] | None = None,
) -> str:
    """Compare old vs new _answers.csv by top-5 chunk IDs and normalized answer text."""
    old_rows = load_answers_csv(old_csv_path)
    new_rows = load_answers_csv(new_csv_path)
    old_by_id = {row["id"]: row for row in old_rows if row.get("id")}

    changed_items: list[dict] = []
    wording_noise_ids: list[str] = []
    identical_count = 0

    for new_row in new_rows:
        qid = new_row.get("id")
        if not qid or qid not in old_by_id:
            continue
        old_row = old_by_id[qid]

        old_ids = _parse_chunk_ids(old_row.get("retrieved_chunk_ids"), limit=5)
        if not old_ids:
            # Old pre-Step-11 CSVs lack chunk IDs, so recover dense top-5 cheaply.
            active_dense = dense_search_fn if dense_search_fn is not None else store.search
            old_ids = [
                h["chunk_id"]
                for h in active_dense(old_row.get("question", ""), k=5)[:5]
                if h.get("chunk_id")
            ]
        new_ids = _parse_chunk_ids(new_row.get("retrieved_chunk_ids"), limit=5)

        if old_ids != new_ids:
            old_set = set(old_ids)
            new_set = set(new_ids)
            changed_items.append(
                {
                    "id": qid,
                    "question": new_row.get("question") or old_row.get("question") or "",
                    "old_answer": str(old_row.get("model_answer") or "")[:200],
                    "new_answer": str(new_row.get("model_answer") or "")[:200],
                    "old_refused": _as_bool(old_row.get("refused")),
                    "new_refused": _as_bool(new_row.get("refused")),
                    "old_grade": str(old_row.get("grade") or "").strip(),
                    "gained": [cid for cid in new_ids if cid not in old_set],
                    "lost": [cid for cid in old_ids if cid not in new_set],
                }
            )
        elif _norm_answer_text(old_row.get("model_answer")) != _norm_answer_text(
            new_row.get("model_answer")
        ):
            wording_noise_ids.append(qid)
        else:
            identical_count += 1

    regrade_ids = [item["id"] for item in changed_items]
    lines = [
        "=" * 80,
        f"COMPARE ANSWERS: {Path(old_csv_path).name} -> {Path(new_csv_path).name}",
        "=" * 80,
        f"(a) Retrieval CHANGED ({len(changed_items)}):",
    ]
    if not changed_items:
        lines.append("  (none)")
    else:
        for item in changed_items:
            lines.append(f"  {item['id']}: {item['question']}")
            lines.append(f"    old refused={item['old_refused']} | answer={item['old_answer']}")
            lines.append(f"    new refused={item['new_refused']} | answer={item['new_answer']}")
            if item["old_grade"]:
                lines.append(f"    old grade={item['old_grade']}")
            lines.append(f"    gained_chunks={item['gained']} | lost_chunks={item['lost']}")
    lines.append(
        "RE-GRADE THESE: " + (", ".join(regrade_ids) if regrade_ids else "(none)")
    )

    lines.append("")
    lines.append(f"(b) LLM wording noise (same retrieval, different text) ({len(wording_noise_ids)}):")
    lines.append("  " + (", ".join(wording_noise_ids) if wording_noise_ids else "(none)"))

    lines.append("")
    lines.append(f"(c) Identical: {identical_count}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocMind retrieval and answers.")
    parser.add_argument("--with-llm", action="store_true", help="Also evaluate LLM answers.")
    parser.add_argument(
        "--delay",
        type=float,
        default=12.0,
        help="Seconds to wait between LLM calls (default: 12).",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Maximum LLM requests to make in this invocation (default: no limit).",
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
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to an existing _answers.csv file to resume.",
    )
    parser.add_argument(
        "--retrieval",
        choices=config.ALLOWED_RETRIEVAL_MODES,
        default=None,
        help="Override RETRIEVAL_MODE for this run only (dense or hybrid).",
    )
    parser.add_argument(
        "--compare-answers",
        nargs=2,
        metavar=("OLD_CSV", "NEW_CSV"),
        default=None,
        help="Compare two _answers.csv files by top-5 retrieved chunk IDs and answers.",
    )
    args = parser.parse_args()

    if args.score:
        score_graded(args.score)
        return

    if args.compare_answers:
        print(compare_answers(args.compare_answers[0], args.compare_answers[1]))
        return

    active_retrieval_mode = config.validate_retrieval_mode(
        args.retrieval if args.retrieval is not None else config.RETRIEVAL_MODE
    )

    try:
        store.load_index()
    except FileNotFoundError:
        print("Run python -m docmind.store first")
        return

    questions = load_questions()
    if args.show_misses:
        if active_retrieval_mode == "dense":
            print(format_miss_analysis(questions, k=args.k))
        else:
            print(
                format_miss_analysis(
                    questions,
                    search_fn=retrieval.get_search_fn(active_retrieval_mode),
                    k=args.k,
                )
            )
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    if active_retrieval_mode == "dense":
        retrieval_rows = run_retrieval_eval(questions, k=args.k)
    else:
        retrieval_rows = run_retrieval_eval(
            questions,
            search_fn=retrieval.get_search_fn(active_retrieval_mode),
            k=args.k,
        )
    retrieval_summary = summarize_retrieval(retrieval_rows)
    _print_retrieval_summary(retrieval_summary)

    answer_rows = None
    answer_summary = None
    answers_csv_path: Path | None = None
    run_llm = args.with_llm or bool(args.resume)
    if run_llm:
        try:
            config.require_api_key()
            current_model = config.require_llm_model()
        except RuntimeError as exc:
            print(exc)
            save_run(
                retrieval_rows,
                retrieval_summary,
                timestamp=stamp,
                retrieval_mode=active_retrieval_mode,
            )
            return

        resume_rows: list[dict] = []
        if args.resume:
            answers_csv_path = Path(args.resume)
            if not answers_csv_path.exists():
                print(f"Resume file not found: {answers_csv_path}")
                return
            resume_rows = load_answers_csv(answers_csv_path)
            try:
                validate_resume_models(resume_rows, current_model)
                validate_resume_retrieval_mode(resume_rows, active_retrieval_mode)
            except ValueError as exc:
                print(exc)
                return
        else:
            answers_csv_path = _DEFAULT_RESULTS_DIR / f"{stamp}_answers.csv"

        answer_pipeline_fn: Callable[[str], dict] = (
            pipeline.answer_question
            if args.retrieval is None
            else (
                lambda q_text: pipeline.answer_question(
                    q_text, retrieval_mode=active_retrieval_mode
                )
            )
        )

        print(f"\nSaving answers to: {answers_csv_path}", flush=True)
        answer_rows, interrupted = _run_answer_loop(
            questions,
            pipeline_fn=answer_pipeline_fn,
            delay_seconds=args.delay,
            output_path=answers_csv_path,
            resume_rows=resume_rows,
            max_requests=args.max_requests,
            retrieval_mode=active_retrieval_mode,
        )
        if interrupted:
            return

        answer_summary = summarize_answers(answer_rows)
        _print_answer_summary(answer_summary)
        _print_final_line(answer_rows, current_model)

    saved = save_run(
        retrieval_rows,
        retrieval_summary,
        answer_rows=answer_rows,
        answer_summary=answer_summary,
        timestamp=stamp,
        answers_path=answers_csv_path,
        retrieval_mode=active_retrieval_mode,
    )
    print("\nSaved evaluation artifacts:")
    for key, path in saved.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
