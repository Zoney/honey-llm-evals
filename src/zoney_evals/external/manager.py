"""Manager for external eval frameworks."""

from pathlib import Path

from git import Repo
from git.exc import GitCommandError

from zoney_evals.external.helm import HELMAdapter
from zoney_evals.external.llm_benchmarks import LLMBenchmarksAdapter
from zoney_evals.external.openai_evals import OpenAIEvalsAdapter


class ExternalEvalManager:
    """Central manager for external eval frameworks."""

    EXTERNAL_DIR = Path(".external_evals")
    REPOSITORIES = {
        "openai": {
            "url": "https://github.com/openai/evals.git",
            "path": EXTERNAL_DIR / "openai-evals",
            "adapter": OpenAIEvalsAdapter,
        },
        "helm": {
            "url": "https://github.com/stanford-crfm/helm.git",
            "path": EXTERNAL_DIR / "helm",
            "adapter": HELMAdapter,
        },
        "llm_benchmarks": {
            "url": "https://github.com/leobeeson/llm_benchmarks.git",
            "path": EXTERNAL_DIR / "llm_benchmarks",
            "adapter": LLMBenchmarksAdapter,
        },
    }

    def __init__(self):
        self.EXTERNAL_DIR.mkdir(exist_ok=True)

    def ensure_synced(self, framework: str | None = None) -> None:
        """
        Ensure external evals are downloaded.

        Args:
            framework: Specific framework to sync, or None for all
        """
        if framework:
            if framework not in self.REPOSITORIES:
                raise ValueError(f"Unknown framework: {framework}")
            self._sync_repo(framework)
        else:
            for framework_name in self.REPOSITORIES:
                self._sync_repo(framework_name)

    def _sync_repo(self, framework: str) -> None:
        """Sync a single repository."""
        repo_info = self.REPOSITORIES[framework]
        repo_path = repo_info["path"]

        if repo_path.exists() and (repo_path / ".git").exists():
            # Repository exists, try to pull updates
            try:
                repo = Repo(repo_path)
                repo.remotes.origin.pull()
            except GitCommandError:
                # If pull fails, that's okay - we'll use what we have
                pass
        else:
            # Clone the repository
            try:
                Repo.clone_from(repo_info["url"], repo_path)
            except GitCommandError as e:
                raise RuntimeError(f"Failed to clone {framework} repository: {str(e)}") from e

    def sync_all(self) -> None:
        """Download/update all external eval repositories."""
        self.ensure_synced()

    def list_available_suites(self) -> dict[str, list[str]]:
        """
        List suites from all external frameworks.

        Returns:
            Dictionary mapping framework names to lists of suite IDs
        """
        suites = {}
        for framework, repo_info in self.REPOSITORIES.items():
            try:
                self.ensure_synced(framework)
                adapter = repo_info["adapter"](repo_info["path"])
                suites[framework] = adapter.list_suites()
            except Exception:
                # If a framework fails, just skip it
                suites[framework] = []
        return suites

    def get_suite_path(self, framework: str, suite_id: str) -> Path | None:
        """
        Get path to an external suite.

        Args:
            framework: Framework name
            suite_id: Suite ID

        Returns:
            Path to suite file, or None if not found
        """
        if framework not in self.REPOSITORIES:
            return None

        self.ensure_synced(framework)
        adapter = self.REPOSITORIES[framework]["adapter"](self.REPOSITORIES[framework]["path"])
        return adapter.get_suite_path(suite_id)
