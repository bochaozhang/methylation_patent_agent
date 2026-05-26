#!/usr/bin/env python3
"""
CLI entry point for the methylation patent intelligence agent.

Usage examples:
  # Basic run with defaults
  python run.py

  # Custom keywords
  python run.py --keywords "DNA methylation,EPIC array,bisulfite sequencing"

  # Specific sources only
  python run.py --sources espacenet google_patents --batch-size 50

  # With time range
  python run.py --time-range "2020,2025"

  # Use local Ollama model
  python run.py --llm-provider ollama --llm-model llama3.1

  # Skip sequence download
  python run.py --skip-sequences
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

import click
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

# Load environment variables
load_dotenv()

console = Console()


def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """Configure logging."""
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )
    # Suppress noisy third-party loggers
    for lib in ["httpx", "httpcore", "openai", "anthropic", "playwright"]:
        logging.getLogger(lib).setLevel(logging.WARNING)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load YAML configuration file."""
    try:
        with open(config_path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        console.print(f"[yellow]Config file {config_path} not found, using defaults[/yellow]")
        return {}


def patch_llm_config(provider: Optional[str], model: Optional[str], config: dict):
    """Override LLM config from CLI args."""
    if provider:
        config.setdefault("llm", {})["provider"] = provider
    if model:
        config.setdefault("llm", {})["model"] = model


@click.command()
@click.option(
    "--keywords", "-k",
    default=None,
    help="Comma-separated core keywords. Default: DNA methylation, EPIC array, etc.",
)
@click.option(
    "--batch-size", "-b",
    default=50,
    show_default=True,
    help="Max patents per source.",
)
@click.option(
    "--time-range", "-t",
    default=None,
    help="Date range e.g. '2020,2025'. Default: no limit.",
)
@click.option(
    "--sources", "-s",
    multiple=True,
    default=["espacenet", "google_patents", "zhhuanli"],
    show_default=True,
    help="Data sources to search. Can specify multiple.",
)
@click.option(
    "--threshold",
    default=0.6,
    show_default=True,
    help="LLM relevance score threshold (0–1).",
)
@click.option(
    "--output", "-o",
    default="output/",
    show_default=True,
    help="Output directory for CSV/Excel exports.",
)
@click.option(
    "--llm-provider",
    default=None,
    help="LLM provider: openai | ollama | anthropic. Overrides config.yaml.",
)
@click.option(
    "--llm-model",
    default=None,
    help="LLM model name. Overrides config.yaml.",
)
@click.option(
    "--skip-sequences",
    is_flag=True,
    default=False,
    help="Skip sequence listing download step.",
)
@click.option(
    "--config", "-c",
    default="config.yaml",
    show_default=True,
    help="Path to config.yaml.",
)
@click.option(
    "--log-level",
    default="INFO",
    show_default=True,
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
    help="Logging level.",
)
def main(
    keywords: Optional[str],
    batch_size: int,
    time_range: Optional[str],
    sources: tuple,
    threshold: float,
    output: str,
    llm_provider: Optional[str],
    llm_model: Optional[str],
    skip_sequences: bool,
    config: str,
    log_level: str,
):
    """
    Methylation Patent Intelligence Agent

    Searches Espacenet, Google Patents, and 专利汇 for DNA methylation
    detection patents, deduplicates by patent family, extracts technical
    content using LLM, and exports structured results.
    """
    # Setup
    cfg = load_config(config)
    setup_logging(
        level=log_level,
        log_file=cfg.get("logging", {}).get("file"),
    )
    patch_llm_config(llm_provider, llm_model, cfg)

    # Apply config overrides to environment
    if llm_provider:
        os.environ["LLM_PROVIDER"] = llm_provider
    if llm_model:
        os.environ["LLM_MODEL"] = llm_model

    # Parse keywords
    core_keywords = (
        [k.strip() for k in keywords.split(",") if k.strip()]
        if keywords
        else [
            "DNA methylation", "EPIC array", "methylation cancer detection",
            "bisulfite sequencing", "cfDNA methylation", "甲基化检测",
        ]
    )

    # Ensure output directory
    Path(output).mkdir(parents=True, exist_ok=True)

    # Print banner
    console.print(Panel.fit(
        "[bold cyan]Methylation Patent Intelligence Agent[/bold cyan]\n"
        f"Sources: {', '.join(sources)}\n"
        f"Keywords: {', '.join(core_keywords[:3])}{'...' if len(core_keywords) > 3 else ''}\n"
        f"Batch size: {batch_size}/source | Threshold: {threshold}",
        title="[bold]Agent Config[/bold]",
    ))

    # Run agent
    from agent.graph import run_agent

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Running patent agent pipeline...", total=None)

        final_state = run_agent(
            core_keywords=core_keywords,
            batch_size_per_source=batch_size,
            time_range=time_range,
            jurisdictions=list(cfg.get("search", {}).get("jurisdictions", [])),
            relevance_threshold=threshold,
            sources=list(sources),
            skip_sequences=skip_sequences,
        )

        progress.update(task, description="Pipeline complete!")

    # Print summary table
    _print_summary(final_state)


def _print_summary(state: dict):
    """Print a rich summary table of results."""
    table = Table(title="Pipeline Results Summary", show_header=True)
    table.add_column("Stage", style="cyan")
    table.add_column("Count", justify="right", style="green")

    table.add_row("Raw results (all sources)", str(len(state.get("raw_results", []))))
    table.add_row("After family annotation", str(len(state.get("deduplicated", []))))
    table.add_row("After relevance filter", str(len(state.get("filtered", []))))
    table.add_row("Technical extractions", str(len(state.get("extracted", []))))
    table.add_row("Sequence files downloaded", str(len(state.get("sequences", []))))
    table.add_row("Errors", str(len(state.get("errors", []))), )

    # EPIC platform count
    epic_count = sum(1 for p in state.get("filtered", []) if p.epic_platform_flag)
    table.add_row("EPIC platform patents", str(epic_count))

    # Unique families
    families = set(p.family_id for p in state.get("deduplicated", []) if p.family_id)
    table.add_row("Unique patent families", str(len(families)))

    console.print(table)
    console.print("\n[bold green]✓ Results saved to output/ directory[/bold green]")
    console.print("[dim]  • output/patents_full.csv[/dim]")
    console.print("[dim]  • output/patents_summary.xlsx[/dim]")
    console.print("[dim]  • data/methylation_patents.db[/dim]")


if __name__ == "__main__":
    main()
