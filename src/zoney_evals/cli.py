"""CLI interface using Typer."""

import time
from datetime import UTC, datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

# Import to trigger .env loading
import zoney_evals  # noqa: F401
from zoney_evals.config import (
    list_model_files,
    list_suite_files,
    load_model_config,
    load_suite_config,
)
from zoney_evals.errors import MissingEnvVarError, ModelAuthError
from zoney_evals.external.manager import ExternalEvalManager
from zoney_evals.io import create_run_dir, write_results_jsonl, write_run_metadata
from zoney_evals.preflight import run_preflight_checks
from zoney_evals.reporting import generate_comparison_report, generate_markdown_report
from zoney_evals.runner import EvaluationRunner
from zoney_evals.schema import Message, RunMetadata

app = typer.Typer(help="Local evaluation harness for Hugging Face models")
console = Console()


@app.command()
def list_models():
    """List all available model configurations."""
    model_files = list_model_files()
    if not model_files:
        console.print("[yellow]No model files found in models/ directory[/yellow]")
        return

    table = Table(title="Available Models")
    table.add_column("File", style="cyan")
    table.add_column("Alias", style="green")

    for model_file in model_files:
        try:
            config = load_model_config(model_file)
            table.add_row(model_file.name, config.alias)
        except Exception as e:
            table.add_row(model_file.name, f"[red]Error: {str(e)}[/red]")

    console.print(table)


@app.command()
def list_suites():
    """List all available test suites (local and external)."""
    # List local suites
    suite_files = list_suite_files()
    local_suites = []
    for suite_file in suite_files:
        try:
            config = load_suite_config(suite_file)
            local_suites.append((suite_file.name, config.suite_id, config.description))
        except Exception:
            pass

    # List external suites
    external_manager = ExternalEvalManager()
    external_suites = {}
    try:
        external_suites = external_manager.list_available_suites()
    except Exception as e:
        console.print(f"[yellow]Warning: Could not load external evals: {str(e)}[/yellow]")

    # Display
    table = Table(title="Available Test Suites")
    table.add_column("Source", style="cyan")
    table.add_column("ID", style="green")
    table.add_column("Description", style="white")

    for file_name, suite_id, description in local_suites:
        table.add_row("local", suite_id, description)

    for framework, suite_ids in external_suites.items():
        for suite_id in suite_ids[:10]:  # Limit to first 10 per framework
            table.add_row(f"external:{framework}", suite_id, f"{framework} eval")

    console.print(table)

    if external_suites:
        total_external = sum(len(ids) for ids in external_suites.values())
        console.print(
            f"\n[yellow]Showing first 10 external suites per framework. Total: {total_external}[/yellow]"
        )


@app.command()
def run(
    suite: str = typer.Argument(
        ..., help="Suite YAML file or external suite ID (e.g., openai:coqa)"
    ),
    models: list[str] | None = typer.Option(None, "--models", "-m", help="Model YAML files"),
    all_models: bool = typer.Option(False, "--all-models", help="Run evaluation for all models"),
):
    """Run an evaluation suite against one or more models."""
    try:
        # Determine if suite is external or local
        suite_config = None
        if ":" in suite:
            # External suite
            framework, suite_id = suite.split(":", 1)
            external_manager = ExternalEvalManager()
            external_manager.ensure_synced(framework)

            adapter_class = external_manager.REPOSITORIES[framework]["adapter"]
            adapter = adapter_class(external_manager.REPOSITORIES[framework]["path"])
            suite_config = adapter.load_suite(suite_id)
        else:
            # Local suite
            suite_path = Path(suite)
            if not suite_path.exists():
                console.print(f"[red]Error: Suite file not found: {suite}[/red]")
                raise typer.Exit(1)
            suite_config = load_suite_config(suite_path)

        # Determine which models to run
        model_configs = []
        if all_models:
            model_files = list_model_files()
            if not model_files:
                console.print("[red]Error: No model files found[/red]")
                raise typer.Exit(1)
            for model_file in model_files:
                model_configs.append(load_model_config(model_file))
        elif models:
            for model_path in models:
                model_file = Path(model_path)
                if not model_file.exists():
                    console.print(f"[red]Error: Model file not found: {model_path}[/red]")
                    raise typer.Exit(1)
                model_configs.append(load_model_config(model_file))
        else:
            console.print("[red]Error: Must specify either --models or --all-models[/red]")
            raise typer.Exit(1)

        # Run pre-flight checks
        run_preflight_checks(model_configs)

        # Run evaluation
        console.print(f"[green]Running evaluation: {suite_config.suite_id}[/green]")
        console.print(f"[green]Models: {', '.join([m.alias for m in model_configs])}[/green]")

        runner = EvaluationRunner()
        results, run_metadata = runner.run_evaluations(model_configs, suite_config)

        # Create run directory
        run_dir = create_run_dir()
        timestamp = datetime.now(UTC).isoformat()
        run_metadata["timestamp"] = timestamp

        # Write results
        write_results_jsonl(run_dir, results)
        write_run_metadata(run_dir, RunMetadata(**run_metadata))

        # Generate report
        model_aliases = [m.alias for m in model_configs]
        generate_markdown_report(results, run_dir, model_aliases)

        console.print("[green]✓ Evaluation complete![/green]")
        console.print(f"[green]Results saved to: {run_dir}[/green]")

    except MissingEnvVarError as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        raise typer.Exit(1)
    except ModelAuthError as e:
        console.print(f"[red]Authentication Error: {str(e)}[/red]")
        raise typer.Exit(1)
    except ImportError as e:
        if "PIL" in str(e) or "pillow" in str(e).lower():
            console.print(f"[red]Error: {str(e)}[/red]")
            console.print("[yellow]Please install pillow: uv add pillow[/yellow]")
        else:
            console.print(f"[red]Import Error: {str(e)}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        raise typer.Exit(1)


@app.command()
def compare(
    run_a: str = typer.Argument(..., help="Path to first run directory"),
    run_b: str = typer.Argument(..., help="Path to second run directory"),
):
    """Compare results from two evaluation runs."""
    try:
        run_a_dir = Path(run_a)
        run_b_dir = Path(run_b)

        if not run_a_dir.exists():
            console.print(f"[red]Error: Run directory not found: {run_a}[/red]")
            raise typer.Exit(1)
        if not run_b_dir.exists():
            console.print(f"[red]Error: Run directory not found: {run_b}[/red]")
            raise typer.Exit(1)

        # Create output directory for comparison
        output_dir = Path("runs") / f"comparison_{run_a_dir.name}_vs_{run_b_dir.name}"
        output_dir.mkdir(parents=True, exist_ok=True)

        generate_comparison_report(run_a_dir, run_b_dir, output_dir)

        console.print("[green]✓ Comparison complete![/green]")
        console.print(f"[green]Report saved to: {output_dir / 'comparison.md'}[/green]")

    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        raise typer.Exit(1)


@app.command()
def test(
    model: str = typer.Argument(..., help="Model YAML file"),
    prompt: str = typer.Argument(..., help="Prompt text to send to the model"),
    system: str | None = typer.Option(
        None, "--system", "-s", help="Optional system message"
    ),
):
    """Test a model with a quick prompt."""
    try:
        # Load model config
        model_file = Path(model)
        if not model_file.exists():
            console.print(f"[red]Error: Model file not found: {model}[/red]")
            raise typer.Exit(1)

        model_config = load_model_config(model_file)

        # Run pre-flight checks
        run_preflight_checks([model_config])

        # Load model
        console.print(f"[cyan]Loading model: {model_config.alias}...[/cyan]")
        runner = EvaluationRunner()
        provider = runner._get_provider(model_config)
        provider.load_model()
        console.print("[green]✓ Model loaded[/green]")

        # Prepare messages
        messages = []
        if system:
            messages.append(Message(role="system", content=system))
        messages.append(Message(role="user", content=prompt))

        # Generate response
        console.print("[cyan]Generating response...[/cyan]")
        start_time = time.time()
        try:
            output_text = provider.generate(messages)
        except Exception as e:
            console.print(f"[red]Error during generation: {str(e)}[/red]")
            import traceback
            console.print(f"[red]{traceback.format_exc()}[/red]")
            raise typer.Exit(1)
        elapsed = time.time() - start_time

        # Display result
        console.print("\n[bold]Response:[/bold]")
        if output_text:
            console.print(output_text)
        else:
            console.print("[yellow](Empty response)[/yellow]")
        console.print(f"\n[yellow]Generated in {elapsed:.2f}s[/yellow]")

    except MissingEnvVarError as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        raise typer.Exit(1)
    except ModelAuthError as e:
        console.print(f"[red]Authentication Error: {str(e)}[/red]")
        raise typer.Exit(1)
    except ImportError as e:
        if "PIL" in str(e) or "pillow" in str(e).lower():
            console.print(f"[red]Error: {str(e)}[/red]")
            console.print("[yellow]Please install pillow: uv add pillow[/yellow]")
        else:
            console.print(f"[red]Import Error: {str(e)}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        raise typer.Exit(1)


@app.command()
def sync_external(
    framework: str | None = typer.Argument(
        None, help="Specific framework to sync, or all if omitted"
    ),
):
    """Manually sync/update external eval repositories."""
    try:
        external_manager = ExternalEvalManager()
        if framework:
            console.print(f"[green]Syncing {framework}...[/green]")
            external_manager.ensure_synced(framework)
            console.print(f"[green]✓ {framework} synced[/green]")
        else:
            console.print("[green]Syncing all external eval repositories...[/green]")
            external_manager.sync_all()
            console.print("[green]✓ All repositories synced[/green]")
    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
