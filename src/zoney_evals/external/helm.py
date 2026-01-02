"""Adapter for HELM framework."""

from pathlib import Path

from zoney_evals.schema import Message, SuiteConfig, TestCase


class HELMAdapter:
    """Adapter for converting HELM benchmarks to internal format."""

    def __init__(self, repo_path: Path):
        self.repo_path = repo_path
        # HELM structure may vary - adjust paths as needed
        self.scenarios_dir = repo_path / "src" / "helm" / "benchmark" / "scenarios"

    def list_suites(self) -> list[str]:
        """
        List available HELM scenario IDs.

        Returns:
            List of scenario IDs
        """
        if not self.scenarios_dir.exists():
            return []

        # HELM scenarios are typically Python files
        suites = []
        for py_file in self.scenarios_dir.rglob("*.py"):
            # Extract scenario name from file
            suite_id = py_file.stem
            suites.append(suite_id)
        return sorted(suites)

    def get_suite_path(self, suite_id: str) -> Path | None:
        """
        Get path to a HELM scenario file.

        Args:
            suite_id: Scenario ID

        Returns:
            Path to scenario file, or None if not found
        """
        scenario_path = self.scenarios_dir / f"{suite_id}.py"
        if scenario_path.exists():
            return scenario_path

        # Try recursive search
        for py_file in self.scenarios_dir.rglob(f"{suite_id}.py"):
            return py_file
        return None

    def load_suite(self, suite_id: str) -> SuiteConfig:
        """
        Load a HELM scenario and convert to internal SuiteConfig format.

        Note: HELM scenarios are Python files, so this is a simplified conversion.
        Full HELM integration would require executing the scenario definitions.

        Args:
            suite_id: Scenario ID

        Returns:
            SuiteConfig instance
        """
        scenario_path = self.get_suite_path(suite_id)
        if scenario_path is None:
            raise ValueError(f"HELM scenario {suite_id} not found")

        # HELM scenarios are Python files, so we can't easily parse them
        # For now, create a placeholder suite
        # In a full implementation, you'd need to import and execute the scenario
        messages = [Message(role="user", content=f"Run HELM scenario: {suite_id}")]
        case = TestCase(
            id=f"{suite_id}_case_0",
            tags=["helm"],
            messages=messages,
        )

        return SuiteConfig(
            suite_id=suite_id,
            version="1.0.0",
            description=f"HELM scenario: {suite_id}",
            cases=[case],
        )
