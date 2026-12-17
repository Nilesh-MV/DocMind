"""In-memory retrieval experiment runner for comparing chunking and prefix settings."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time
from typing import Callable

from docmind import chunking, config, embeddings, evaluate, ingest, store

_DEFAULT_RESULTS_DIR = config.PROJECT_ROOT / "eval" / "results"
_DEFAULT_QUESTIONS_PATH = config.PROJECT_ROOT / "eval" / "questions.json"

# One-change-at-a-time ablation suite anchored to the baseline configuration.
EXPERIMENTS: list[dict] = [
    {"name": "baseline", "chunk_size": 600, "overlap": 100, "use_prefix": True},
    {"name": "prefix_off", "chunk_size": 600, "overlap": 100, "use_prefix": False},
    {"name": "overlap_200", "chunk_size": 600, "overlap": 200, "use_prefix": True},
    {"name": "chunk_400", "chunk_size": 400, "overlap": 100, "use_prefix": True},
    {"name": "chunk_900", "chunk_size": 900, "overlap": 100, "use_prefix": True},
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
) -> dict:
    """Chunk, build an in-memory index, and evaluate retrieval without touching disk."""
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
    index = build_index_fn(chunks, use_prefix=use_prefix)
    seconds = time.perf_counter() - t0

    rows = evaluate.run_retrieval_eval(
        eval_questions,
        search_fn=lambda q, k=10: search_fn(index, chunks, q, k=k),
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
        "per_question_ranks": per_question_ranks,
    }


def compute_flips(
    baseline_result: dict,
    exp_result: dict,
    cutoff: int = 5,
) -> tuple[list[str], list[str]]:
    """Return (gained_ids, lost_ids) comparing top-k page hits against the baseline."""
    base_ranks = {
        r["id"]: r["page_rank"] for r in baseline_result["per_question_ranks"]
    }
    gained: list[str] = []
    lost: list[str] = []

    for item in exp_result["per_question_ranks"]:
        qid = item["id"]
        b_rank = base_ranks.get(qid)
        e_rank = item["page_rank"]
        b_hit = b_rank is not None and b_rank <= cutoff
        e_hit = e_rank is not None and e_rank <= cutoff
        if not b_hit and e_hit:
            gained.append(qid)
        elif b_hit and not e_hit:
            lost.append(qid)

    return gained, lost


def save_experiment_results(
    result: dict,
    results_dir: str | Path = _DEFAULT_RESULTS_DIR,
    timestamp: str | None = None,
) -> tuple[Path, Path]:
    """Append one summary row to experiments.csv and write per-question ranks JSON."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")

    csv_path = out_dir / "experiments.csv"
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    row = {field: result.get(field, "") for field in _CSV_FIELDS}
    row["timestamp"] = stamp

    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    ranks_path = out_dir / f"{stamp}_exp_{result['name']}.json"
    ranks_payload = {
        "timestamp": stamp,
        "name": result["name"],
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


def _print_summary_table(results: list[dict], baseline_result: dict) -> None:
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
    args = parser.parse_args()

    try:
        selected = _select_experiments(args.only)
    except ValueError as exc:
        print(exc)
        return

    print("Loading and cleaning PDFs once ...", flush=True)
    cleaned_pages = ingest.clean_pages(ingest.load_all_pdfs())
    questions = evaluate.load_questions(_DEFAULT_QUESTIONS_PATH)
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
        )
        results.append(res)
        save_experiment_results(res, timestamp=stamp)

        if exp["name"] == "baseline":
            hits_5 = round(res["page_hit_at_5"] * res["answerable_count"])
            if hits_5 != 18 or res["answerable_count"] != 23:
                print(
                    f"WARNING: Expected baseline page hit@5 to be 18/23, "
                    f"got {hits_5}/{res['answerable_count']}.",
                    flush=True,
                )

    _print_summary_table(results, results[0])


if __name__ == "__main__":
    main()
