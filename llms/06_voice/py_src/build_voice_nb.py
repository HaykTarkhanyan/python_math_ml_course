"""Assemble and execute llms/06_voice/14_voice_solution.ipynb (video 14, voice in and out; outline 14_voice_OUTLINE.md).
The instructor's demo in class; students read the saved run.

The functions shown in the notebook are copied from voice_lib.py (inspect.getsource), so what students read is what was
measured. The repeated paid work happened once, in py_src/v14_runs.py; the notebook reads its results/*.json and makes a
few calls of each kind (about $0.03 per execution, on the same ledger, hard cap $1.00 for the whole video).
Cells tagged "live" need a microphone or loudspeakers: they are shown, and skipped when the notebook is built.

Run with the project venv (~2-3 min):
    ./ma/.venv/Scripts/python.exe llms/06_voice/py_src/build_voice_nb.py
    ./ma/.venv/Scripts/python.exe llms/06_voice/py_src/build_voice_nb.py --markdown-only     # text changes, no calls
Writes 14_voice_solution.html next to the notebook (non_essential/notebook_to_html.py).
"""
import argparse
import inspect
import logging
import subprocess
import sys
import time
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve()
CH = HERE.parents[1]
REPO_ROOT = HERE.parents[3]
sys.path.insert(0, str(CH))
import voice_lib as V  # noqa: E402

OUT = CH / "14_voice_solution.ipynb"
CELLS = []
log = logging.getLogger("build_voice_nb")


def md(src):
    CELLS.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src, live=False):
    cell = nbf.v4.new_code_cell(src.strip("\n"))
    if live:
        cell.metadata["tags"] = ["live"]
    CELLS.append(cell)


def show(*names, before="", after=""):
    """The source of these functions, straight from voice_lib.py."""
    parts = [inspect.getsource(getattr(V, name)).rstrip() for name in names]
    code("\n\n\n".join(([before.strip("\n")] if before else []) + parts + ([after.strip("\n")] if after else [])))


def build_cells():
    from v14_nb_text import write        # the lesson itself, kept apart from this machinery
    CELLS.clear()
    write(md, code, show)


def export_html():
    subprocess.run([sys.executable, str(REPO_ROOT / "non_essential" / "notebook_to_html.py"), str(OUT)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown-only", action="store_true", help="refresh the text, keep the outputs, call nothing")
    args = ap.parse_args()
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(REPO_ROOT / "logs" / "build_voice_nb.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    build_cells()
    if args.markdown_only:
        old = nbf.read(OUT, as_version=4)
        if [c.cell_type for c in old.cells] != [c.cell_type for c in CELLS] or any(
                a.source != b.source for a, b in zip(old.cells, CELLS) if a.cell_type == "code"):
            raise SystemExit("the code cells changed since the last run: rebuild and execute instead")
        for a, b in zip(old.cells, CELLS):
            if a.cell_type == "markdown":
                a.source = b.source
        nbf.write(old, OUT)
        log.info(f"text refreshed in {OUT}")
        export_html()
        return

    kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb = nbf.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = kernelspec
    nb.metadata["language_info"] = {"name": "python"}
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    class SkipLive(NotebookClient):
        async def async_execute_cell(self, cell, cell_index, **kw):
            if "live" in cell.metadata.get("tags", []):
                return cell
            return await super().async_execute_cell(cell, cell_index, **kw)

    before, t0 = V.spent(), time.perf_counter()
    try:
        SkipLive(nb, timeout=600, kernel_name="ma", startup_timeout=300,
                 resources={"metadata": {"path": str(CH)}}).execute()
    except CellExecutionError:
        nbf.write(nb, OUT)
        log.error(f"a cell failed after {time.perf_counter() - t0:.0f} s; partial notebook in {OUT}; "
                  f"ledger ${V.spent():.4f}")
        raise
    nb.metadata["kernelspec"] = kernelspec
    nbf.write(nb, OUT)
    log.info(f"executed in {time.perf_counter() - t0:.0f} s, {len(CELLS)} cells, this run cost "
             f"${V.spent() - before:.4f}, ledger ${V.spent():.4f}")
    export_html()


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
    main()
