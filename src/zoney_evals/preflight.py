"""Pre-flight checks before running evaluations."""

import importlib
import os
import shutil
import subprocess

import typer
from rich.console import Console
from rich.prompt import Confirm

from zoney_evals.errors import MissingEnvVarError
from zoney_evals.schema import ModelConfig

console = Console()


def check_dependency(module_name: str, package_name: str | None = None) -> bool:
    """
    Check if a Python module is available.

    Args:
        module_name: Name of the module to check (e.g., "PIL")
        package_name: Name of the package to install if missing (e.g., "pillow")

    Returns:
        True if module is available, False otherwise
    """
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        if package_name:
            console.print(f"[yellow]Warning: {module_name} is required but not installed.[/yellow]")
            console.print(f"[yellow]Package name: {package_name}[/yellow]")
            if Confirm.ask(
                f"Would you like to install {package_name} now?",
                default=True,
            ):
                try:
                    # Find uv executable
                    uv_cmd = shutil.which("uv")
                    if not uv_cmd:
                        console.print("[red]Error: uv command not found in PATH[/red]")
                        console.print("[yellow]Please install uv or add it to your PATH[/yellow]")
                        return False

                    # Use uv to install the package
                    subprocess.run(
                        [uv_cmd, "add", package_name],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    console.print(f"[green]✓ Installed {package_name}[/green]")
                    # Try importing again
                    importlib.import_module(module_name)
                    return True
                except subprocess.CalledProcessError as e:
                    console.print(f"[red]Failed to install {package_name}[/red]")
                    console.print(f"[yellow]Error output: {e.stderr}[/yellow]")
                    console.print(
                        f"[yellow]Please install it manually: uv add {package_name}[/yellow]"
                    )
                    return False
            else:
                console.print(
                    f"[yellow]Please install {package_name} manually: uv add {package_name}[/yellow]"
                )
                return False
        return False


def check_hf_token_for_gated_models(model_configs: list[ModelConfig]) -> None:
    """
    Check if HF_TOKEN is set when using gated models.

    Args:
        model_configs: List of model configurations to check

    Raises:
        MissingEnvVarError: If HF_TOKEN is missing and gated models are detected
    """
    # Common gated model patterns
    gated_model_patterns = [
        "google/gemma",
        "NbAiLab/borealis",
        "meta-llama",
    ]

    has_gated_model = False
    gated_model_ids = []

    for model_config in model_configs:
        for pattern in gated_model_patterns:
            if pattern in model_config.model_id.lower():
                has_gated_model = True
                gated_model_ids.append(model_config.model_id)
                break

    if has_gated_model:
        token = os.getenv("HF_TOKEN")
        if not token:
            model_list = ", ".join(set(gated_model_ids))
            raise MissingEnvVarError(
                "HF_TOKEN",
                f"accessing gated models ({model_list})",
                "your_hf_token_here",
            )


def run_preflight_checks(model_configs: list[ModelConfig]) -> None:
    """
    Run all pre-flight checks before evaluation.

    Args:
        model_configs: List of model configurations to check

    Raises:
        MissingEnvVarError: If required environment variables are missing
        SystemExit: If required dependencies cannot be installed
    """
    console.print("[cyan]Running pre-flight checks...[/cyan]")

    # Check for PIL/pillow (required for some processors)
    # We check this proactively since it's commonly needed
    if not check_dependency("PIL", "pillow"):
        console.print("[red]Error: PIL (pillow) is required but not available.[/red]")
        console.print(
            "[yellow]Some models require PIL for image processing. Please install it:[/yellow]"
        )
        console.print("[yellow]  uv add pillow[/yellow]")
        raise typer.Exit(1)

    # Check for HF_TOKEN if gated models are being used
    try:
        check_hf_token_for_gated_models(model_configs)
    except MissingEnvVarError as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        raise typer.Exit(1)

    console.print("[green]✓ Pre-flight checks passed[/green]")
