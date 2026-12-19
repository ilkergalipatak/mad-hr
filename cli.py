"""MAD-HR command-line interface.

Usage:
    python cli.py ask "Your question"
    python cli.py ask "Your question" --details     # also show router and agent drafts
"""
from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.panel import Panel

from src.orchestrator.pipeline import MADHRPipeline
from src.schemas import PipelineResult
from src.utils import setup_console

setup_console()
app = typer.Typer(add_completion=False, help="MAD-HR: RAG with hierarchical conflict resolution")
console = Console()


@app.callback()
def _main() -> None:
    """MAD-HR command-line interface."""


def _print(result: PipelineResult, details: bool) -> None:
    v = result.verdict

    if details:
        console.print(
            Panel(
                f"[bold]general_query:[/bold] {result.router.general_query}\n"
                f"[bold]special_query:[/bold] {result.router.special_query}\n"
                f"[bold]conflict_probability:[/bold] {result.router.conflict_probability}",
                title="Router",
                border_style="cyan",
            )
        )
        for title, resp, style in (
            ("Advocate (general collection)", result.advocate, "blue"),
            ("Opponent (special collection)", result.opponent, "magenta"),
        ):
            console.print(
                Panel(
                    f"{resp.draft_answer}\n\n[dim]Claims: {resp.claims}[/dim]",
                    title=f"{title}: {resp.latency_s}s",
                    border_style=style,
                )
            )

    status = (
        "[bold red]CONFLICT DETECTED: hierarchical resolution applied[/bold red]"
        if v.conflict_detected
        else "[bold green]No conflict: structured synthesis applied[/bold green]"
    )
    body = f"{status}\n\n{v.final_answer}"
    if v.conflict_detected:
        body += (
            f"\n\n[dim]Overridden provision: {v.overridden_provision}"
            f"\nApplicable provision: {v.applicable_provision}"
            f"\nJustification: {v.justification}[/dim]"
        )
    sources = ", ".join(sorted({c.source_file for c in v.all_citations if c.source_file}))
    body += f"\n\n[dim]Sources: {sources}[/dim]"
    console.print(Panel(body, title="Judge: final answer", border_style="green"))
    console.print(f"[dim]Total time: {result.total_latency_s}s[/dim]")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question"),
    details: bool = typer.Option(False, "--details", "-d", help="Show router output and agent drafts"),
) -> None:
    """Answer a question with the MAD-HR pipeline."""
    with console.status("[cyan]Running the MAD-HR pipeline..."):
        result = asyncio.run(MADHRPipeline().run(question))
    _print(result, details)


if __name__ == "__main__":
    app()
