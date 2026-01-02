"""I/O utilities for creating run directories and writing results."""

import json
from datetime import UTC, datetime
from pathlib import Path

from zoney_evals.schema import RunMetadata, RunResult


def ensure_runs_dir() -> Path:
    """
    Ensure the runs/ directory exists.

    Returns:
        Path to the runs directory
    """
    runs_dir = Path("runs")
    runs_dir.mkdir(exist_ok=True)
    return runs_dir


def create_run_dir() -> Path:
    """
    Create a timestamped run directory.

    Returns:
        Path to the created run directory
    """
    runs_dir = ensure_runs_dir()
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    run_dir = runs_dir / timestamp
    run_dir.mkdir(exist_ok=True)
    return run_dir


def write_run_metadata(run_dir: Path, metadata: RunMetadata) -> None:
    """
    Write run metadata to run_meta.json.

    Args:
        run_dir: Directory for this run
        metadata: Metadata to write
    """
    meta_path = run_dir / "run_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata.model_dump(), f, indent=2, ensure_ascii=False)


def write_results_jsonl(run_dir: Path, results: list[RunResult]) -> None:
    """
    Write results to results.jsonl.

    Args:
        run_dir: Directory for this run
        results: List of results to write
    """
    results_path = run_dir / "results.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for result in results:
            json.dump(result.model_dump(), f, ensure_ascii=False)
            f.write("\n")


def read_results_jsonl(run_dir: Path) -> list[RunResult]:
    """
    Read results from results.jsonl.

    Args:
        run_dir: Directory for this run

    Returns:
        List of RunResult objects
    """
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        return []

    results = []
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                results.append(RunResult(**data))
    return results
