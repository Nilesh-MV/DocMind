import os
from pathlib import Path

import pytest

# The tests use the embedding model that is already downloaded. Never wait on
# the network for it (a slow or offline connection made one test take 70 s).
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _snapshot_eval_results(results_dir: Path) -> dict[str, tuple[int, int]]:
    """Capture relative paths and (mtime_ns, size) for every file under eval/results."""
    if not results_dir.exists():
        return {}
    return {
        p.relative_to(results_dir).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(results_dir.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="session", autouse=True)
def guard_eval_results_dir():
    """Fail the test session if any test creates, deletes, or modifies eval/results files."""
    results_dir = Path(__file__).resolve().parent.parent / "eval" / "results"
    before = _snapshot_eval_results(results_dir)
    yield
    after = _snapshot_eval_results(results_dir)

    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(name for name in set(before) & set(after) if before[name] != after[name])

    if added or removed or changed:
        pytest.fail(
            "Test session modified eval/results/: "
            f"added={added}, removed={removed}, changed={changed}"
        )


@pytest.fixture(autouse=True)
def block_real_llm_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent real Gemini calls during tests unless a fake client or fake call_llm is used."""
    from docmind import config, generate

    real_call_llm = generate.call_llm

    def _guarded_call_llm(prompt: str, client=None, *args, **kwargs):
        if client is None:
            raise AssertionError("A test tried to call the real LLM")
        return real_call_llm(prompt, client, *args, **kwargs)

    def _blocked_genai_client(*args, **kwargs):
        raise AssertionError("A test tried to call the real LLM")

    monkeypatch.setattr(generate, "call_llm", _guarded_call_llm)
    monkeypatch.setattr(generate.genai, "Client", _blocked_genai_client)
    monkeypatch.setattr(config, "LLM_API_KEY", None)
