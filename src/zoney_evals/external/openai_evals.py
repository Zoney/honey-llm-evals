"""Adapter for OpenAI Evals framework."""

from pathlib import Path

import yaml

from zoney_evals.schema import Message, SuiteConfig, TestCase


class OpenAIEvalsAdapter:
    """Adapter for converting OpenAI Evals to internal format."""

    def __init__(self, repo_path: Path):
        self.repo_path = repo_path
        self.evals_dir = repo_path / "evals" / "registry" / "evals"
        self.data_dir = repo_path / "evals" / "registry" / "data"

    def list_suites(self) -> list[str]:
        """
        List available OpenAI eval suite IDs.

        Returns:
            List of suite IDs (YAML file names without extension)
        """
        if not self.evals_dir.exists():
            return []

        suites = []
        for yaml_file in self.evals_dir.glob("*.yaml"):
            suites.append(yaml_file.stem)
        return sorted(suites)

    def get_suite_path(self, suite_id: str) -> Path | None:
        """
        Get path to a suite YAML file.

        Args:
            suite_id: Suite ID (YAML file name without extension)

        Returns:
            Path to suite file, or None if not found
        """
        suite_path = self.evals_dir / f"{suite_id}.yaml"
        if suite_path.exists():
            return suite_path
        return None

    def load_suite(self, suite_id: str) -> SuiteConfig:
        """
        Load an OpenAI eval and convert to internal SuiteConfig format.

        Args:
            suite_id: Suite ID

        Returns:
            SuiteConfig instance
        """
        suite_path = self.get_suite_path(suite_id)
        if suite_path is None:
            raise ValueError(f"Suite {suite_id} not found")

        with open(suite_path, encoding="utf-8") as f:
            eval_data = yaml.safe_load(f)

        # OpenAI evals have an 'eval' key with the eval definition
        eval_def = eval_data.get("eval", {})

        # Extract suite metadata
        suite_id_clean = suite_id
        version = eval_def.get("version", "1.0.0")
        description = eval_def.get("description", f"OpenAI Eval: {suite_id}")

        # Convert test cases
        # OpenAI evals typically have 'args' with test cases
        cases = []
        args = eval_def.get("args", [])

        # Try to load data file if specified
        data_file = eval_def.get("data", None)
        test_data = []
        if data_file:
            data_path = self.data_dir / data_file
            if data_path.exists():
                import json

                with open(data_path, encoding="utf-8") as f:
                    if data_path.suffix == ".jsonl":
                        for line in f:
                            if line.strip():
                                test_data.append(json.loads(line))
                    else:
                        test_data = json.load(f)

        # Convert test cases
        # This is a simplified conversion - OpenAI evals can be complex
        # For now, we'll create basic cases from the args or data
        if test_data:
            for i, item in enumerate(test_data):
                # Try to extract input/output from common OpenAI eval formats
                input_text = item.get("input", item.get("prompt", str(item)))

                messages = [Message(role="user", content=str(input_text))]
                case = TestCase(
                    id=f"{suite_id}_case_{i}",
                    tags=["openai-eval"],
                    messages=messages,
                )
                cases.append(case)
        elif args:
            # Use args directly
            for i, arg in enumerate(args):
                input_text = str(arg.get("input", arg))
                messages = [Message(role="user", content=input_text)]
                case = TestCase(
                    id=f"{suite_id}_case_{i}",
                    tags=["openai-eval"],
                    messages=messages,
                )
                cases.append(case)
        else:
            # Fallback: create a single case
            messages = [Message(role="user", content=f"Run OpenAI eval: {suite_id}")]
            cases.append(
                TestCase(
                    id=f"{suite_id}_case_0",
                    tags=["openai-eval"],
                    messages=messages,
                )
            )

        return SuiteConfig(
            suite_id=suite_id_clean,
            version=version,
            description=description,
            cases=cases,
        )
