"""Reporting utilities for generating Markdown reports."""

from collections import defaultdict
from pathlib import Path

from zoney_evals.schema import RunResult


def generate_markdown_report(results: list[RunResult], run_dir: Path, models: list[str]) -> None:
    """
    Generate a Markdown report from results.

    Args:
        results: List of RunResult objects
        run_dir: Directory to write the report to
        models: List of model aliases that were run
    """
    report_path = run_dir / "report.md"

    # Group results by case
    results_by_case: dict[str, list[RunResult]] = defaultdict(list)
    for result in results:
        results_by_case[result.case_id].append(result)

    # Calculate stats
    total_cases = len(results_by_case)
    stats_by_model: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "passed": 0, "failed": 0}
    )

    for result in results:
        stats_by_model[result.model_alias]["total"] += 1
        if result.error:
            stats_by_model[result.model_alias]["failed"] += 1
        elif result.check_results:
            if result.check_results.passed:
                stats_by_model[result.model_alias]["passed"] += 1
            else:
                stats_by_model[result.model_alias]["failed"] += 1
        else:
            stats_by_model[result.model_alias]["passed"] += 1

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Evaluation Report\n\n")
        f.write(f"**Total Test Cases:** {total_cases}\n")
        f.write(f"**Models Evaluated:** {', '.join(models)}\n\n")

        # Summary stats
        f.write("## Summary Statistics\n\n")
        f.write("| Model | Total | Passed | Failed |\n")
        f.write("|-------|-------|--------|--------|\n")
        for model in models:
            stats = stats_by_model[model]
            f.write(f"| {model} | {stats['total']} | {stats['passed']} | {stats['failed']} |\n")
        f.write("\n")

        # Per-case results
        f.write("## Per-Case Results\n\n")

        for case_id in sorted(results_by_case.keys()):
            case_results = results_by_case[case_id]
            f.write(f"### Case: {case_id}\n\n")

            # Show prompt (from first result, they should all be the same)
            if case_results:
                first_result = case_results[0]
                f.write("**Prompt:**\n\n")
                for msg in first_result.prompt_messages:
                    f.write(f"- **{msg.role}**: {msg.content}\n")
                f.write("\n")

            # Show outputs side-by-side if multiple models
            if len(case_results) > 1:
                f.write("| Model | Output | Checks |\n")
                f.write("|-------|--------|--------|\n")
                for result in case_results:
                    output_preview = (
                        result.error
                        if result.error
                        else (
                            result.output_text[:200] + "..."
                            if len(result.output_text) > 200
                            else result.output_text
                        )
                    )
                    check_info = ""
                    if result.check_results:
                        if result.check_results.passed:
                            check_info = "✅ All checks passed"
                        else:
                            check_info = "❌ " + "; ".join(result.check_results.errors[:2])
                    f.write(
                        f"| {result.model_alias} | {output_preview.replace(chr(10), ' ')} | {check_info} |\n"
                    )
                f.write("\n")
            else:
                # Single model output
                result = case_results[0]
                if result.error:
                    f.write(f"**Error:** {result.error}\n\n")
                else:
                    f.write(f"**Output:**\n```\n{result.output_text}\n```\n\n")
                    if result.check_results:
                        if result.check_results.passed:
                            f.write("✅ **All checks passed**\n\n")
                        else:
                            f.write("❌ **Checks failed:**\n")
                            for error in result.check_results.errors:
                                f.write(f"- {error}\n")
                            f.write("\n")

            f.write("---\n\n")


def generate_comparison_report(run_a_dir: Path, run_b_dir: Path, output_dir: Path) -> None:
    """
    Generate a comparison report between two runs.

    Args:
        run_a_dir: Directory of first run
        run_b_dir: Directory of second run
        output_dir: Directory to write comparison report to
    """
    from zoney_evals.io import read_results_jsonl

    results_a = read_results_jsonl(run_a_dir)
    results_b = read_results_jsonl(run_b_dir)

    # Group by case
    results_a_by_case: dict[str, list[RunResult]] = defaultdict(list)
    results_b_by_case: dict[str, list[RunResult]] = defaultdict(list)

    for result in results_a:
        results_a_by_case[result.case_id].append(result)
    for result in results_b:
        results_b_by_case[result.case_id].append(result)

    report_path = output_dir / "comparison.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Run Comparison Report\n\n")
        f.write(f"**Run A:** {run_a_dir.name}\n")
        f.write(f"**Run B:** {run_b_dir.name}\n\n")

        all_cases = set(results_a_by_case.keys()) | set(results_b_by_case.keys())

        for case_id in sorted(all_cases):
            f.write(f"## Case: {case_id}\n\n")

            results_a_case = results_a_by_case.get(case_id, [])
            results_b_case = results_b_by_case.get(case_id, [])

            f.write("| Run | Model | Output | Checks |\n")
            f.write("|-----|-------|--------|--------|\n")

            for result in results_a_case:
                output_preview = (
                    result.error
                    if result.error
                    else (
                        result.output_text[:150] + "..."
                        if len(result.output_text) > 150
                        else result.output_text
                    )
                )
                check_info = ""
                if result.check_results and not result.check_results.passed:
                    check_info = "❌ " + "; ".join(result.check_results.errors[:1])
                elif result.check_results:
                    check_info = "✅"
                f.write(
                    f"| A | {result.model_alias} | {output_preview.replace(chr(10), ' ')} | {check_info} |\n"
                )

            for result in results_b_case:
                output_preview = (
                    result.error
                    if result.error
                    else (
                        result.output_text[:150] + "..."
                        if len(result.output_text) > 150
                        else result.output_text
                    )
                )
                check_info = ""
                if result.check_results and not result.check_results.passed:
                    check_info = "❌ " + "; ".join(result.check_results.errors[:1])
                elif result.check_results:
                    check_info = "✅"
                f.write(
                    f"| B | {result.model_alias} | {output_preview.replace(chr(10), ' ')} | {check_info} |\n"
                )

            f.write("\n---\n\n")
