"""
run_pipeline.py — End-to-end pipeline: ETL → Train → Evaluate → Promote.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --trials 50 --skip-etl
"""
import sys
import os
# Force UTF-8 output on Windows to avoid cp1252 codec errors
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import json
import typer
from pathlib import Path
from rich.console import Console
from rich.table import Table

sys.path.append(str(Path(__file__).resolve().parent.parent))

app_cli = typer.Typer()
console = Console(highlight=False)


@app_cli.command()
def main(
    trials:   int  = typer.Option(20,    help="Optuna tuning trials per model"),
    skip_etl: bool = typer.Option(False, help="Skip ETL if features already exist"),
):
    console.print("\n[bold magenta]Smart Behavior Prediction Pipeline[/]\n")

    # ── ETL ──────────────────────────────────────────────────────────────────
    if not skip_etl:
        console.print("[bold yellow]> Running ETL pipeline...[/]")
        from src.pipeline.etl_flow import run_etl
        n = run_etl()
        console.print(f"  [green]OK[/] {n:,} feature rows ready\n")
    else:
        console.print("[dim]  >  ETL skipped\n[/]")

    # ── Train ─────────────────────────────────────────────────────────────────
    console.print(f"[bold yellow]> Training all models ({trials} Optuna trials each)...[/]")
    from src.model.train import train_all
    results = train_all(n_trials=trials)
    console.print("  [green]OK[/] Training complete\n")

    # ── Print metrics table ───────────────────────────────────────────────────
    table = Table(title="Model Training Results", style="bold")
    table.add_column("Model",     style="cyan")
    table.add_column("Accuracy",  justify="right")
    table.add_column("F1",        justify="right")
    table.add_column("AUC-ROC",   justify="right")
    table.add_column("RMSE",      justify="right")

    for mt, res in results.items():
        m = res.get("metrics", {})
        table.add_row(
            mt,
            f"{m.get('accuracy', '-'):.4f}" if "accuracy" in m else "-",
            f"{m.get('f1', '-'):.4f}"       if "f1" in m       else "-",
            f"{m.get('roc_auc', '-'):.4f}"  if "roc_auc" in m  else "-",
            f"{m.get('rmse', '-'):.4f}"     if "rmse" in m     else "-",
        )
    console.print(table)

    # ── Promote best to Production ────────────────────────────────────────────
    console.print("\n[bold yellow]> Promoting models to Production...[/]")
    from src.mlops.registry import list_model_versions, promote_to_production
    from config import MODEL_NAMES

    for mt in MODEL_NAMES:
        versions = list_model_versions(mt)
        if versions:
            latest = max(versions, key=lambda v: int(v["version"]))
            try:
                promote_to_production(mt, latest["version"])
                console.print(f"  [green]OK[/] {mt} v{latest['version']} -> Production")
            except Exception as e:
                console.print(f"  [red]WARN[/]  {mt}: {e}")

    console.print("\n[bold green]Pipeline complete! Start the API with scripts/start_all.py[/]\n")


if __name__ == "__main__":
    app_cli()
