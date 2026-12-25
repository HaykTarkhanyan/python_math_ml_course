"""Shared by the two notebook builders of video 11: collect cells, execute, export HTML, or refresh only the text."""
import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

REPO_ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "11_news_search" / "notebooks"
CELLS = []
log = logging.getLogger("news_search_nb")


def md(source):
    CELLS.append(nbf.v4.new_markdown_cell(source.strip("\n")))


def code(source):
    CELLS.append(nbf.v4.new_code_cell(source.strip("\n")))


def refresh_text(path):
    """Copy the markdown cells into the executed notebook. Fails if any code cell changed since the run."""
    old = nbf.read(path, as_version=4)
    if [c.cell_type for c in old.cells] != [c.cell_type for c in CELLS] or any(
            a.source != b.source for a, b in zip(old.cells, CELLS) if a.cell_type == "code"):
        raise SystemExit("the code cells changed since the last run: rebuild and execute instead")
    for old_cell, new_cell in zip(old.cells, CELLS):
        if old_cell.cell_type == "markdown":
            old_cell.source = new_cell.source
    nbf.write(old, path)
    log.info(f"text refreshed in {path.name}")


def execute(path, cell_timeout):
    kernelspec = {"name": "ma", "display_name": "Python (ma)", "language": "python"}
    notebook = nbf.v4.new_notebook(cells=CELLS)
    notebook.metadata["kernelspec"] = kernelspec
    notebook.metadata["language_info"] = {"name": "python"}
    path.parent.mkdir(exist_ok=True)
    started = time.perf_counter()

    def progress(cell, cell_index):
        if cell.cell_type == "code":
            log.info(f"cell {cell_index + 1}/{len(CELLS)}, {time.perf_counter() - started:.0f} s elapsed")

    try:
        NotebookClient(notebook, timeout=cell_timeout, kernel_name="ma", startup_timeout=300,
                       on_cell_executed=lambda cell, cell_index, execute_reply: progress(cell, cell_index),
                       resources={"metadata": {"path": str(path.parent)}}).execute()
    except CellExecutionError:
        nbf.write(notebook, path)     # keep the outputs so far for debugging, then fail
        log.error(f"a cell failed after {time.perf_counter() - started:.0f} s; partial notebook in {path}")
        raise
    notebook.metadata["kernelspec"] = kernelspec
    nbf.write(notebook, path)
    log.info(f"executed {len(CELLS)} cells in {time.perf_counter() - started:.0f} s, wrote {path}")


def build(name, cell_timeout=300):
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown-only", action="store_true", help="refresh the text, keep code and outputs")
    arguments = parser.parse_args()
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(REPO_ROOT / "logs" / f"build_{name}.log", encoding="utf-8")])
    path = NOTEBOOK_DIR / f"{name}.ipynb"
    refresh_text(path) if arguments.markdown_only else execute(path, cell_timeout)
    subprocess.run([sys.executable, str(REPO_ROOT / "non_essential" / "notebook_to_html.py"), "--dark", str(path)],
                   check=True)
