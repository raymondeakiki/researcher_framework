#!/usr/bin/env python3
"""
main.py — AI Researcher Framework CLI

Usage:
    python main.py "Research the current state of solid-state batteries"
    python main.py "CRISPR gene editing advances" --model gpt-4o-mini
    python main.py "Quantum error correction" --output ./reports --no-verbose
"""

import logging
import os
import sys
from pathlib import Path

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.table import Table

load_dotenv()

console = Console()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("research_framework.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def _print_banner() -> None:
    title = Text()
    title.append("AI Researcher Framework\n", style="bold cyan")
    title.append("Multi-Agent Academic Research System\n", style="dim white")
    title.append(
        "Powered by CrewAI · OpenAI GPT · ArXiv · Semantic Scholar", style="dim italic"
    )
    console.print(Panel(title, border_style="cyan", padding=(1, 4)))


def _print_pipeline_overview() -> None:
    console.print(
        "\n[dim]Pipeline:[/dim] "
        "[cyan]Orchestrator[/cyan] → "
        "[green]Retrieval[/green] → "
        "[yellow]Analysis[/yellow] → "
        "[red]Critique[/red] → "
        "[magenta]Synthesis[/magenta] → "
        "[blue]Citation[/blue]\n"
    )


def _print_integrity_report(integrity) -> None:
    """Render the integrity score as a Rich table."""
    color = integrity.score_color()
    label = integrity.score_label()

    table = Table(title="Integrity Report", border_style="dim", show_header=False)
    table.add_column("Field", style="bold")
    table.add_column("Value")

    table.add_row(
        "Score",
        f"[{color}]{integrity.score}/100 — {label}[/{color}]"
    )
    table.add_row("Verdict", f"[bold]{integrity.verdict.value}[/bold]")

    if integrity.flagged_issues:
        issues_text = "\n".join(
            f"• [{fi.severity.value}] {fi.issue}" for fi in integrity.flagged_issues
        )
        table.add_row("Flagged Issues", issues_text)
    else:
        table.add_row("Flagged Issues", "[green]None[/green]")

    table.add_row("Recommendation", integrity.recommendation[:200])
    console.print(table)


@click.command()
@click.argument("topic")
@click.option("--model", default="gpt-4o", show_default=True,
              help="OpenAI model (e.g. gpt-4o, gpt-4o-mini, gpt-4-turbo)")
@click.option("--output", default=None, type=click.Path(),
              help="Directory to save the report (default: ./outputs/)")
@click.option("--verbose/--no-verbose", default=True, show_default=True,
              help="Show detailed per-agent reasoning steps")
def research(topic: str, model: str, output: str, verbose: bool) -> None:
    """
    Launch the AI Researcher Framework on a given TOPIC.

    \b
    Examples:
        python main.py "Large language models in drug discovery"
        python main.py "Renewable energy storage solutions"
        python main.py "Federated learning for healthcare privacy"
    """
    _print_banner()

    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "\n[bold red]Error:[/bold red] OPENAI_API_KEY is not set.\n"
            "Create a [bold].env[/bold] file from [bold].env.example[/bold] "
            "and add your key, or export it as an environment variable.",
            style="red",
        )
        sys.exit(1)

    output_dir = Path(output) if output else None
    console.print(f"[bold]Topic :[/bold] {topic}")
    console.print(f"[bold]Model :[/bold] {model}")
    console.print(f"[bold]Output:[/bold] {output_dir or Path('outputs/')}")
    _print_pipeline_overview()

    try:
        from src.crew.research_crew import ResearchCrew

        with console.status("[bold cyan]Initializing research crew...[/]", spinner="dots"):
            crew = ResearchCrew(topic=topic, model=model, verbose=verbose)

        console.print("[bold green]✓[/bold green] Crew initialized. Starting pipeline...\n")
        console.rule("[dim]Research Pipeline Running[/dim]")

        report, integrity = crew.run(output_dir=output_dir)

        console.rule("[dim]Pipeline Complete[/dim]")
        console.print("\n[bold green]✓ Research complete![/bold green]\n")

        # Display real integrity score
        _print_integrity_report(integrity)
        console.print()

        # Report preview
        preview = (
            report[:600] + "\n\n[dim]...(truncated — see full report in outputs/)[/dim]"
        )
        console.print(
            Panel(
                preview,
                title="[bold]Report Preview[/bold]",
                border_style="green",
                padding=(1, 2),
            )
        )

    except KeyboardInterrupt:
        console.print("\n[yellow]Research interrupted by user.[/yellow]")
        sys.exit(0)

    except FileNotFoundError as exc:
        console.print(f"\n[bold red]Configuration Error:[/bold red] {exc}", style="red")
        sys.exit(1)

    except Exception as exc:
        logger.exception("Research pipeline failed.")
        console.print(f"\n[bold red]Error:[/bold red] {exc}", style="red")
        console.print("Full traceback written to [bold]research_framework.log[/bold]", style="dim")
        sys.exit(1)


if __name__ == "__main__":
    research()
