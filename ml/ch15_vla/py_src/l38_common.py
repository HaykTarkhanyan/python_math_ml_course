"""Shared by the scripts of L38 (vision-language-action models): folders, colours, logging, a canvas in inches, checks.

Copied from llms/20_anatomy_2026/py_src/anatomy_common.py on 2026-12-30 (each deck keeps its own copy).

Colours of the block (ml/ch21_physical_ai/BLOCK_PLAN.md): blue = real / observed, red = predicted by a model,
orange = action, green = goal, grey = everything else.
"""
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

warnings.filterwarnings("error", message=".*missing from.*font.*")        # an Armenian letter must never print as a box

SEED = 509
HERE = Path(__file__).resolve()
CH, ROOT = HERE.parents[1], HERE.parents[3]
FIG, RESULTS, LOGS = CH / "fig", CH / "results", ROOT / "logs"

RED, BLUE, ORANGE, GREEN = "#D90012", "#0033A0", "#F2A800", "#1A7F37"
INK, GREY, LIGHT = "#222222", "#777777", "#BBBBBB"
T_RED, T_BLUE, T_ORANGE, T_GREEN, T_GREY = "#F9D2D5", "#CFD8EE", "#FCE9B8", "#D5EFDB", "#EEEEEE"
FS, FS_S = 8, 7

plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": FS, "axes.linewidth": 0.6,
                     "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "axes.labelsize": FS_S,
                     "axes.titlesize": FS, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK})


def setup_logging(name):
    LOGS.mkdir(exist_ok=True)
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def check(name, got, want, tol=None):
    """Every number a slide prints goes through here: the script stops when the arithmetic and the slide differ."""
    ok = got == want if tol is None else abs(got - want) <= tol
    if not ok:
        raise ValueError(f"{name}: got {got!r}, the slide prints {want!r}")


def load_json(name):
    p = RESULTS / name
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing - run the script that measures it first")
    return json.loads(p.read_text(encoding="utf-8"))


def canvas(w, h):
    """An empty drawing area whose coordinates are inches on the slide."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", fc="white", ec=GREY, fs=FS_S, color=INK, lw=0.8, bold=False, r=0.04, **kw):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal", **kw)


def rect(ax, x, y, w, h, fc, ec=GREY, lw=0.8, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, **kw))


def arrow(ax, p, q, color=GREY, lw=1.0, style="-|>", ls="-", rad=0.0, ms=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, color=color, lw=lw, linestyle=ls, mutation_scale=ms,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def matrix(ax, x, y, M, cell=0.3, fc="white", ec=GREY, fs=FS_S, fmt="{:g}", color=INK, h=None, colors=None):
    """A matrix of numbers in boxes; (x, y) is the top-left corner. Returns its width and height."""
    rows, cols = len(M), len(M[0])
    ch = h or cell
    for i, row in enumerate(M):
        for j, v in enumerate(row):
            f = colors[i][j] if colors else fc
            rect(ax, x + j * cell, y - (i + 1) * ch, cell, ch, f, ec, 0.6)
            ax.text(x + (j + 0.5) * cell, y - (i + 0.5) * ch, v if isinstance(v, str) else fmt.format(v),
                    ha="center", va="center", fontsize=fs, color=color)
    return cols * cell, rows * ch


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def assert_texts_inside(fig, name):
    fig.canvas.draw()
    r, fb, hidden = fig.canvas.get_renderer(), fig.bbox, set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    hidden |= {id(tick.label1), id(tick.label2)}
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in hidden:
            continue
        b = t.get_window_extent(r)
        if b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1 or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1:
            raise ValueError(f"{name}: text {t.get_text()!r} leaves the figure")


def save(fig, name, log):
    assert_texts_inside(fig, name)
    out = FIG / name
    for attempt in range(1, 6):        # transient Windows lock (errno 22), see _learnings
        try:
            fig.savefig(out, metadata={"CreationDate": None})   # same figure -> same bytes
            break
        except OSError as e:
            if e.errno != 22 or attempt == 5:
                log.error(f"could not write {out}: {e}")
                raise
            log.warning(f"errno 22 on {out.name}, retry {attempt}/4")
            time.sleep(1)
    plt.close(fig)
    log.info(f"saved {name}")
