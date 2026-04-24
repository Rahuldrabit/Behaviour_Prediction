"""
start_all.py — Launch API + open dashboard in browser.

Usage:
    python scripts/start_all.py
    python scripts/start_all.py --port 8080 --no-browser
"""
import sys
import os
# Force UTF-8 output on Windows to avoid cp1252 codec errors
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import subprocess
import webbrowser
import time
import typer
from pathlib import Path
from rich.console import Console

sys.path.append(str(Path(__file__).resolve().parent.parent))
console = Console(highlight=False)
app_cli = typer.Typer()


@app_cli.command()
def main(
    port:       int  = typer.Option(8000,  help="API port"),
    no_browser: bool = typer.Option(False, help="Don't open browser"),
):
    console.print("\n[bold cyan]Smart Behavior Prediction System[/]")
    console.print("[dim]-------------------------------------[/]")
    console.print(f"  API Docs  : [link]http://localhost:{port}/docs[/link]")
    console.print(f"  Dashboard : [link]http://localhost:{port}/dashboard[/link]")
    console.print(f"  MLflow UI : run [bold]mlflow ui[/bold] in another terminal")
    console.print("[dim]-------------------------------------[/]\n")
    console.print("[yellow]Press Ctrl+C to stop[/]\n")

    if not no_browser:
        def _open():
            time.sleep(2.5)
            webbrowser.open(f"http://localhost:{port}/dashboard")
        import threading
        threading.Thread(target=_open, daemon=True).start()

    # Launch uvicorn
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    app_cli()
