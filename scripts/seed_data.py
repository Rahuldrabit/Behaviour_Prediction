"""
seed_data.py — Generate initial synthetic dataset and run ETL.
Run this once before training models.

Usage:
    python scripts/seed_data.py
    python scripts/seed_data.py --users 5000 --days 60
"""
import sys
import os
# Force UTF-8 output on Windows to avoid cp1252 codec errors
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import typer
from pathlib import Path
from rich.console import Console

sys.path.append(str(Path(__file__).resolve().parent.parent))

app_cli = typer.Typer()
console = Console(highlight=False)


@app_cli.command()
def main(
    users: int = typer.Option(10_000, help="Number of simulated users"),
    days:  int = typer.Option(90,     help="Number of days to simulate"),
):
    console.print("\n[bold cyan]Smart Behavior Prediction System - Data Seed[/]")
    console.print("[dim]" + "-" * 45 + "[/]\n")

    # Step 1: Simulate
    console.print("[bold yellow]Step 1/3 - Generating synthetic user logs...[/]")
    from src.data_ingestion.simulator import generate_logs
    df = generate_logs(n_users=users, days=days, save=True)
    console.print(f"  [green]OK[/] Generated [bold]{len(df):,}[/] rows for [bold]{users:,}[/] users\n")

    # Step 2: ETL
    console.print("[bold yellow]Step 2/3 - Running ETL pipeline...[/]")
    from src.pipeline.etl_flow import run_etl
    n = run_etl()
    console.print(f"  [green]OK[/] Feature store updated with [bold]{n:,}[/] user vectors\n")

    # Step 3: Summary
    console.print("[bold yellow]Step 3/3 - Segment Summary[/]")
    seg_counts = df["segment"].value_counts()
    for seg, count in seg_counts.items():
        pct = count / len(df) * 100
        bar = "#" * int(pct / 2)
        console.print(f"  {seg:10s} [{bar:<25}] {count:7,}  ({pct:.1f}%)")

    console.print("\n[bold green]Seeding complete! Run scripts/run_pipeline.py to train models.[/]\n")


if __name__ == "__main__":
    app_cli()
