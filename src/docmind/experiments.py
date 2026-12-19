"""In-memory retrieval experiment runner for comparing chunking and prefix settings."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time
from typing import Callable

from docmind import chunking, config, embeddings, evaluate, ingest, retrieval, store

_DEFAULT_RESULTS_DIR = config.PROJECT_ROOT / "eval" / "results"
_DEFAULT_QUESTIONS_PATH = config.PROJECT_ROOT / "eval" / "questions.json"

# One-change-at-a-time ablation suite anchored to the baseline configuration.
EXPERIMENTS: list[dict] = [
    {"name": "baseline", "chunk_size": 600, "overlap": 100, "use_prefix": True},
    {"name": "prefix_off", "chunk_size": 600, "overlap": 100, "use_prefix": False},
    {"name": "overlap_200", "chunk_size": 600, "overlap": 200, "use_prefix": True},
    {"name": "chunk_400", "chunk_size": 400, "overlap": 100, "use_prefix": True},
    {"name": "chunk_900", "chunk_size": 900, "overlap": 100, "use_prefix": True},
    {"name": "bm25_only", "chunk_size": 600, "overlap": 100, "use_prefix": True},
    {"name": "hybrid", "chunk_size": 600, "overlap": 100, "use_prefix": True},
]

_CSV_FIELDS = [
    "timestamp",
    "name",
    "chunk_size",
    "overlap",
    "use_prefix",
    "n_chunks",
    "page_hit_at_1",
    "page_hit_at_3",
    "page_hit_at_5",
    "page_hit_at_10",
    "chunk_hit_at_1",
    "chunk_hit_at_3",
    "chunk_hit_at_5",
    "chunk_hit_at_10",
    "page_mrr",
    "chunk_mrr",
    "seconds",
    "git_hash",
    "questions_file",
]


def _git_short_hash() -> str:
    """Return the current git short commit hash, or empty string if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return ""


def run_experiment(
    name: str,
    chunk_size: int,
    overlap: int,
    use_prefix: bool,
    cleaned_pages: list[dict] | None = None,
    questions: list[dict] | None = None,
    build_index_fn: Callable[..., object] = store.build_index,
    search_fn: Callable[..., list[dict]] = store.search_in_memory,
    questions_file: str | None = None,
) -> dict:
    """Chunk, build in-memory index(es), and evaluate retrieval without touching disk."""
    q_name = questions_file or _DEFAULT_QUESTIONS_PATH.name
    pages = (
        cleaned_pages
        if cleaned_pages is not None
        else ingest.clean_pages(ingest.load_all_pdfs())
    )
    eval_questions = (
        questions if questions is not None else evaluate.load_questions(_DEFAULT_QUESTIONS_PATH)
    )

    chunks = chunking.chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=overlap)

    t0 = time.perf_counter()
    if name == "bm25_only" and build_index_fn is store.build_index and search_fn is store.search_in_memory:
        bm25 = retrieval.build_bm25(chunks, use_prefix=use_prefix)
        seconds = time.perf_counter() - t0
        eval_search = lambda q, k=10: retrieval.bm25_search_in_memory(bm25, chunks, q, k=k)
    elif name == "hybrid" and build_index_fn is store.build_index and search_fn is store.search_in_memory:
        index = store.build_index(chunks, use_prefix=use_prefix)
        bm25 = retrieval.build_bm25(chunks, use_prefix=use_prefix)
        seconds = time.perf_counter() - t0
        eval_search = lambda q, k=10: retrieval.hybrid_search_in_memory(
            index, chunks, bm25, q, k=k
        )
    else:
        index = build_index_fn(chunks, use_prefix=use_prefix)
        seconds = time.perf_counter() - t0
        eval_search = lambda q, k=10: search_fn(index, chunks, q, k=k)

    rows = evaluate.run_retrieval_eval(
        eval_questions,
        search_fn=eval_search,
        k=10,
    )
    summary = evaluate.summarize_retrieval(rows)

    per_question_ranks = [
        {
            "id": r["id"],
            "page_rank": r["page_rank"],
            "chunk_rank": r["chunk_rank"],
        }
        for r in rows
        if r["answerable"]
    ]

    page_metrics = summary["page"]
    chunk_metrics = summary["chunk"]
    return {
        "name": name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "use_prefix": use_prefix,
        "n_chunks": len(chunks),
        "answerable_count": summary["answerable_count"],
        "page_hit_at_1": page_metrics["hit_at_1"],
        "page_hit_at_3": page_metrics["hit_at_3"],
        "page_hit_at_5": page_metrics["hit_at_5"],
        "page_hit_at_10": page_metrics["hit_at_10"],
        "chunk_hit_at_1": chunk_metrics["hit_at_1"],
        "chunk_hit_at_3": chunk_metrics["hit_at_3"],
        "chunk_hit_at_5": chunk_metrics["hit_at_5"],
        "chunk_hit_at_10": chunk_metrics["hit_at_10"],
        "page_mrr": page_metrics["mrr"],
        "chunk_mrr": chunk_metrics["mrr"],
        "seconds": round(seconds, 2),
        "git_hash": _git_short_hash(),
        "questions_file": q_name,
        "per_question_ranks": per_question_ranks,
    }


def _get_ranks(result: dict) -> list[dict]:
    """Read per-question rank rows from either an in-memory result or a saved JSON dict."""
    return result.get("per_question_ranks") or result.get("ranks") or []


def compute_flips(
    baseline_result: dict,
    exp_result: dict,
    cutoff: int = 5,
    field: str = "page_rank",
) -> tuple[list[str], list[str]]:
    """Return (gained_ids, lost_ids) comparing top-k hits on `field` against baseline."""
    base_ranks = {r["id"]: r.get(field) for r in _get_ranks(baseline_result)}
    gained: list[str] = []
    lost: list[str] = []

    for item in _get_ranks(exp_result):
        qid = item["id"]
        b_rank = base_ranks.get(qid)
        e_rank = item.get(field)
        b_hit = b_rank is not None and b_rank <= cutoff
        e_hit = e_rank is not None and e_rank <= cutoff
        if not b_hit and e_hit:
            gained.append(qid)
        elif b_hit and not e_hit:
            lost.append(qid)

    return gained, lost


def _right_page_wrong_passage(ranks: list[dict], cutoff: int = 5) -> list[str]:
    """Return question IDs whose page hit top-k but whose evidence chunk did not."""
    return [
        r["id"]
        for r in ranks
        if (r.get("page_rank") is not None and r["page_rank"] <= cutoff)
        and (r.get("chunk_rank") is None or r["chunk_rank"] > cutoff)
    ]


def _fmt_rank(rank: int | None) -> str:
    return "-" if rank is None else str(rank)


def compare_experiments(
    baseline_data: dict,
    exp_data: dict,
    cutoff: int = 5,
) -> str:
    """Format page/chunk hit@5, flips, right-page/wrong-passage IDs, and rank diffs."""
    base_name = baseline_data.get("name", "baseline")
    exp_name = exp_data.get("name", "experiment")
    base_ranks = _get_ranks(baseline_data)
    exp_ranks = _get_ranks(exp_data)

    def _hit_count(ranks: list[dict], field: str) -> str:
        hits = sum(
            1 for r in ranks if r.get(field) is not None and r[field] <= cutoff
        )
        return f"{hits}/{len(ranks)}"

    page_gained, page_lost = compute_flips(
        baseline_data, exp_data, cutoff=cutoff, field="page_rank"
    )
    chunk_gained, chunk_lost = compute_flips(
        baseline_data, exp_data, cutoff=cutoff, field="chunk_rank"
    )
    base_rpwp = _right_page_wrong_passage(base_ranks, cutoff=cutoff)
    exp_rpwp = _right_page_wrong_passage(exp_ranks, cutoff=cutoff)

    flipped_ids = set(page_gained + page_lost + chunk_gained + chunk_lost)
    base_by_id = {r["id"]: r for r in base_ranks}
    exp_by_id = {r["id"]: r for r in exp_ranks}
    ordered_flipped = [r["id"] for r in base_ranks if r["id"] in flipped_ids]
    for r in exp_ranks:
        if r["id"] in flipped_ids and r["id"] not in base_by_id:
            ordered_flipped.append(r["id"])

    lines = [
        "=" * 76,
        f"COMPARE: {base_name} vs {exp_name} (top {cutoff})",
        "=" * 76,
        f"  {base_name:<14} -> page hit@{cutoff}: {_hit_count(base_ranks, 'page_rank')}, "
        f"chunk hit@{cutoff}: {_hit_count(base_ranks, 'chunk_rank')}",
        f"  {exp_name:<14} -> page hit@{cutoff}: {_hit_count(exp_ranks, 'page_rank')}, "
        f"chunk hit@{cutoff}: {_hit_count(exp_ranks, 'chunk_rank')}",
        "",
        f"PAGE flips within top {cutoff}:",
        f"  GAINED: {page_gained}",
        f"  LOST  : {page_lost}",
        f"CHUNK flips within top {cutoff}:",
        f"  GAINED: {chunk_gained}",
        f"  LOST  : {chunk_lost}",
        "",
        "Right page, wrong passage (page in top 5, chunk missed/above 5):",
        f"  {base_name:<14}: {base_rpwp}",
        f"  {exp_name:<14}: {exp_rpwp}",
        "",
        "Flipped question ranks (page / chunk):",
    ]

    if not ordered_flipped:
        lines.append("  (none)")
    else:
        for qid in ordered_flipped:
            b = base_by_id.get(qid, {})
            e = exp_by_id.get(qid, {})
            lines.append(
                f"  {qid}: {base_name}(page={_fmt_rank(b.get('page_rank'))}, "
                f"chunk={_fmt_rank(b.get('chunk_rank'))}) -> "
                f"{exp_name}(page={_fmt_rank(e.get('page_rank'))}, "
                f"chunk={_fmt_rank(e.get('chunk_rank'))})"
            )

    return "\n".join(lines)


def save_experiment_results(
    result: dict,
    results_dir: str | Path | None = None,
    timestamp: str | None = None,
) -> tuple[Path, Path]:
    """Append one summary row to experiments.csv and write per-question ranks JSON."""
    out_dir = Path(results_dir) if results_dir is not None else _DEFAULT_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")

    csv_path = out_dir / "experiments.csv"
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    q_name = result.get("questions_file") or _DEFAULT_QUESTIONS_PATH.name
    row = {field: result.get(field, "") for field in _CSV_FIELDS}
    row["timestamp"] = stamp
    row["questions_file"] = q_name

    # Upgrade legacy CSV files in place if a new column (e.g. questions_file) was added.
    if not write_header:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            existing_fields = reader.fieldnames or []
            existing_rows = list(reader) if existing_fields != _CSV_FIELDS else None
        if existing_rows is not None:
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
                writer.writeheader()
                for prev in existing_rows:
                    writer.writerow({field: prev.get(field, "") for field in _CSV_FIELDS})

    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    q_stem = Path(q_name).stem
    ranks_path = out_dir / f"{stamp}_exp_{q_stem}_{result['name']}.json"
    ranks_payload = {
        "timestamp": stamp,
        "name": result["name"],
        "questions_file": q_name,
        "chunk_size": result["chunk_size"],
        "overlap": result["overlap"],
        "use_prefix": result["use_prefix"],
        "n_chunks": result["n_chunks"],
        "seconds": result["seconds"],
        "git_hash": result["git_hash"],
        "ranks": result["per_question_ranks"],
    }
    ranks_path.write_text(json.dumps(ranks_payload, indent=2), encoding="utf-8")
    return csv_path, ranks_path


def _hits_str(rate: float, total: int) -> str:
    return f"{round(rate * total)}/{total}"


def _resolve_questions_path(raw_path: str | Path | None) -> tuple[Path, bool]:
    """Resolve the questions path and report whether it matches the default eval set."""
    if raw_path is None:
        return _DEFAULT_QUESTIONS_PATH, True
    candidate = Path(raw_path)
    if not candidate.is_absolute() and not candidate.exists():
        alt = config.PROJECT_ROOT / candidate
        if alt.exists():
            candidate = alt
    is_default = candidate.resolve() == _DEFAULT_QUESTIONS_PATH.resolve()
    return candidate, is_default


def _check_baseline(result: dict, is_default_questions: bool) -> str | None:
    """Warn on 18/23 regression for default questions, or print custom baseline counts."""
    total = result["answerable_count"]
    page_hits_5 = round(result["page_hit_at_5"] * total)
    if is_default_questions:
        if page_hits_5 != 18 or total != 23:
            return (
                f"WARNING: Expected baseline page hit@5 to be 18/23, "
                f"got {page_hits_5}/{total}."
            )
        return None
    chunk_hits_5 = _hits_str(result["chunk_hit_at_5"], total)
    q_name = result.get("questions_file", "custom")
    return f"Baseline ({q_name}): page hit@5={page_hits_5}/{total}, chunk hit@5={chunk_hits_5}"


def _print_summary_table(
    results: list[dict],
    baseline_result: dict,
    is_default_questions: bool = True,
) -> None:
    print("\n" + "=" * 88)
    print("RETRIEVAL EXPERIMENTS SUMMARY")
    print("=" * 88)
    print(
        f"{'Name':<14} {'Chunks':>7} {'Page@5':>8} {'Page@10':>8} "
        f"{'PageMRR':>8} {'Chunk@5':>8} {'Time(s)':>8}"
    )
    print("-" * 68)
    for res in results:
        total = res["answerable_count"]
        print(
            f"{res['name']:<14} {res['n_chunks']:>7} "
            f"{_hits_str(res['page_hit_at_5'], total):>8} "
            f"{_hits_str(res['page_hit_at_10'], total):>8} "
            f"{res['page_mrr']:>8.3f} "
            f"{_hits_str(res['chunk_hit_at_5'], total):>8} "
            f"{res['seconds']:>8.2f}"
        )

    print("\nFlips vs baseline (page hit@5):")
    for res in results:
        if res["name"] == "baseline":
            continue
        gained, lost = compute_flips(baseline_result, res, cutoff=5)
        print(f"  {res['name']:<12}: GAINED={gained} | LOST={lost}")

    if not is_default_questions:
        print("\nNon-default questions breakdown (chunk & MRR):")
        for res in results:
            total = res["answerable_count"]
            print(
                f"  {res['name']:<12}: chunk hit@5={_hits_str(res['chunk_hit_at_5'], total)}, "
                f"page MRR={res['page_mrr']:.3f}, chunk MRR={res['chunk_mrr']:.3f}"
            )
        print("\nFlips vs baseline (chunk hit@5):")
        for res in results:
            if res["name"] == "baseline":
                continue
            gained, lost = compute_flips(
                baseline_result, res, cutoff=5, field="chunk_rank"
            )
            print(f"  {res['name']:<12}: GAINED={gained} | LOST={lost}")

    retrieval_rpwp = [res for res in results if res["name"] in ("bm25_only", "hybrid")]
    if retrieval_rpwp:
        print("\nRight page, wrong passage (top 5):")
        for res in retrieval_rpwp:
            rpwp = _right_page_wrong_passage(res["per_question_ranks"], cutoff=5)
            print(f"  {res['name']:<12}: {rpwp}")


def _select_experiments(only: str | None) -> list[dict]:
    """Always run baseline first, followed by all experiments or the single --only target."""
    if only is None:
        return list(EXPERIMENTS)

    by_name = {exp["name"]: exp for exp in EXPERIMENTS}
    if only not in by_name:
        valid = ", ".join(by_name)
        raise ValueError(f"Unknown experiment {only!r}. Valid options: {valid}")
    if only == "baseline":
        return [by_name["baseline"]]
    return [by_name["baseline"], by_name[only]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocMind retrieval experiments.")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Run baseline plus one named experiment (e.g. prefix_off).",
    )
    parser.add_argument(
        "--questions",
        type=str,
        default=None,
        help="Path to questions JSON file (default: eval/questions.json).",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "EXPERIMENT_JSON"),
        default=None,
        help="Compare two saved experiment JSON files without loading models.",
    )
    args = parser.parse_args()

    if args.compare:
        base_path, exp_path = Path(args.compare[0]), Path(args.compare[1])
        baseline_data = json.loads(base_path.read_text(encoding="utf-8"))
        exp_data = json.loads(exp_path.read_text(encoding="utf-8"))
        print(compare_experiments(baseline_data, exp_data))
        return

    try:
        selected = _select_experiments(args.only)
    except ValueError as exc:
        print(exc)
        return

    questions_path, is_default_questions = _resolve_questions_path(args.questions)

    print("Loading and cleaning PDFs once ...", flush=True)
    cleaned_pages = ingest.clean_pages(ingest.load_all_pdfs())
    questions = evaluate.load_questions(questions_path)
    # Warm up the embedding model before timing so baseline seconds match other runs.
    embeddings.load_model()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results: list[dict] = []

    for exp in selected:
        print(
            f"\nRunning {exp['name']} (chunk_size={exp['chunk_size']}, "
            f"overlap={exp['overlap']}, use_prefix={exp['use_prefix']}) ...",
            flush=True,
        )
        res = run_experiment(
            exp["name"],
            chunk_size=exp["chunk_size"],
            overlap=exp["overlap"],
            use_prefix=exp["use_prefix"],
            cleaned_pages=cleaned_pages,
            questions=questions,
            questions_file=questions_path.name,
        )
        results.append(res)
        save_experiment_results(res, timestamp=stamp)

        if exp["name"] == "baseline":
            msg = _check_baseline(res, is_default_questions=is_default_questions)
            if msg:
                print(msg, flush=True)

    _print_summary_table(
        results, results[0], is_default_questions=is_default_questions
    )


if __name__ == "__main__":
    main()
