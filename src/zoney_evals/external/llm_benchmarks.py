"""Adapter for llm_benchmarks framework."""

from pathlib import Path

import yaml

from zoney_evals.schema import Message, SuiteConfig, TestCase


class LLMBenchmarksAdapter:
    """Adapter for converting llm_benchmarks to internal format."""

    def __init__(self, repo_path: Path):
        self.repo_path = repo_path
        # Adjust paths based on actual llm_benchmarks structure
        self.benchmarks_dir = repo_path / "benchmarks"

    def list_suites(self) -> list[str]:
        """
        List available llm_benchmarks suite IDs.

        Returns:
            List of suite IDs
        """
        if not self.benchmarks_dir.exists():
            return []

        suites = []
        # Look for YAML or JSON files
        for yaml_file in self.benchmarks_dir.glob("*.yaml"):
            suites.append(yaml_file.stem)
        for yaml_file in self.benchmarks_dir.glob("*.yml"):
            suites.append(yaml_file.stem)
        return sorted(suites)

    def get_suite_path(self, suite_id: str) -> Path | None:
        """
        Get path to a benchmark file.

        Args:
            suite_id: Benchmark ID

        Returns:
            Path to benchmark file, or None if not found
        """
        for ext in [".yaml", ".yml", ".json"]:
            benchmark_path = self.benchmarks_dir / f"{suite_id}{ext}"
            if benchmark_path.exists():
                return benchmark_path
        return None

    def load_suite(self, suite_id: str) -> SuiteConfig:
        """
        Load a benchmark and convert to internal SuiteConfig format.

        Args:
            suite_id: Benchmark ID

        Returns:
            SuiteConfig instance
        """
        benchmark_path = self.get_suite_path(suite_id)
        if benchmark_path is None:
            raise ValueError(f"Benchmark {suite_id} not found")

        # Try to load as YAML first
        if benchmark_path.suffix in [".yaml", ".yml"]:
            with open(benchmark_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
        else:
            import json

            with open(benchmark_path, encoding="utf-8") as f:
                data = json.load(f)

        # Extract metadata
        suite_id_clean = suite_id
        version = data.get("version", "1.0.0")
        description = data.get("description", f"llm_benchmarks: {suite_id}")

        # Convert test cases
        cases = []
        test_items = data.get("tests", data.get("cases", data.get("data", [])))

        for i, item in enumerate(test_items):
            if isinstance(item, dict):
                input_text = item.get("input", item.get("prompt", item.get("question", str(item))))
            else:
                input_text = str(item)

            messages = [Message(role="user", content=str(input_text))]
            case = TestCase(
                id=f"{suite_id}_case_{i}",
                tags=["llm-benchmarks"],
                messages=messages,
            )
            cases.append(case)

        if not cases:
            # Fallback: create a single case
            messages = [Message(role="user", content=f"Run benchmark: {suite_id}")]
            cases.append(
                TestCase(
                    id=f"{suite_id}_case_0",
                    tags=["llm-benchmarks"],
                    messages=messages,
                )
            )

        return SuiteConfig(
            suite_id=suite_id_clean,
            version=version,
            description=description,
            cases=cases,
        )
