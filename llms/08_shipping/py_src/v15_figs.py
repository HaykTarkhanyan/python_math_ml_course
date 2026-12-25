"""Figures of deck 15 (15_shipping.tex), drawn at slide size. Everything measured is read from results/.

  fig/v15_01_coldopen.pdf   30 visitors: how long each one waits, `async def` against `def`     (v15_load.json)
  fig/v15_02_parts.pdf      page, door, agent, model, tools                                     (illustration)
  fig/v15_03_load.pdf       the last visitor's wait, by number of visitors                      (v15_load.json)
  fig/v15_04_health.pdf     slowest health check during the same runs                           (v15_load.json)
  fig/v15_05_places.pdf     answered and refused, with and without 10 places                    (v15_limits.json)
  fig/v15_06_cap.pdf        a crowd at the cap, our budget against a naive one                  (v15_cap.json)
  fig/v15_07_address.pdf    a limit per address, one address against 30 invented ones           (v15_limits.json)
  fig/v15_08_container.pdf  image, container, port                                              (illustration)
  fig/v15_09_layers.pdf     which layers are made again                                         (illustration)
  fig/v15_10_crowd.pdf      real visitors at once                                               (v15_crowd.json)
  fig/v15_11_split.pdf      where the seconds of a real question go                             (v15_real.json)
  fig/v15_12_connections.pdf  seconds in tools, a new connection per request against a kept one (v15_connections.json)

Run from the repo root (~10 s):
    ./ma/.venv/Scripts/python.exe llms/08_shipping/py_src/v15_figs.py
"""
import json
import logging
import sys
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

CH = Path(__file__).resolve().parents[1]
FIG, RESULTS = CH / "fig", CH / "results"
BLUE, RED, ORANGE, GREY, GREEN = "#1E46A0", "#C81E28", "#E6A01E", "#8A8A8A", "#008C46"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
log = logging.getLogger("v15_figs")


def save(fig, name):
    path = FIG / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None})       # same input, same file
    plt.close(fig)
    log.info(f"saved {path.name} ({path.stat().st_size / 1024:.0f} KB)")


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def middle_run(runs, value):
    return sorted(runs, key=value)[len(runs) // 2]


def load_runs(path, visitors):
    return [b for b in read("v15_load")["batches"] if (b["path"], b["visitors"]) == (path, visitors)]


def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color=BLUE, fill=0.08, size=8, weight="normal", va="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", lw=1, ec=color,
                                fc=matplotlib.colors.to_rgba(color, fill)))
    ax.text(x + w / 2, y + (h / 2 if va == "center" else h - 0.08), text, ha="center", va=va, size=size, weight=weight,
            linespacing=1.25)


def arrow(ax, a, b, color="black", style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=9, lw=1.1, color=color, shrinkA=1, shrinkB=1))


def coldopen():
    fig, axes = plt.subplots(1, 2, figsize=(5.1, 2.0), sharey=True, layout="constrained")
    for ax, path, color, title in ((axes[0], "/ask_async", RED, "async def ask(...)"), (axes[1], "/ask", BLUE, "def ask(...)")):
        run = middle_run(load_runs(path, 30), lambda b: b["seconds"][-1])
        ax.bar(range(1, 31), run["seconds"], color=color, width=0.8)
        ax.set_title(title, size=8.5, family="DejaVu Sans Mono", loc="left", color=color)
        ax.set_xlabel("visitors, sorted by waiting time", size=8)
        ax.set_xticks([1, 10, 20, 30])
        ax.annotate(f"the last one: {run['seconds'][-1]:.0f} s", (30, run["seconds"][-1]), xytext=(29, run["seconds"][-1] + 7),
                    ha="right", size=8.5, weight="bold", color=color)
    axes[0].set_ylabel("seconds of waiting", size=8)
    axes[0].set_ylim(0, 112)
    save(fig, "v15_01_coldopen")


def parts():
    fig, ax = canvas(5.5, 2.35)
    box(ax, 0.05, 0.95, 0.95, 0.75, "the page\n(browser)", ORANGE)
    ax.add_patch(FancyBboxPatch((1.45, 0.12), 2.55, 2.08, boxstyle="round,pad=0,rounding_size=0.08", lw=1, ec=GREY, fc="#FAFAFA", ls="--"))
    ax.text(2.72, 2.11, "your server", ha="center", va="top", size=8, color=GREY)
    box(ax, 1.58, 0.95, 0.95, 0.75, "the door\nPOST /ask", RED, 0.12, weight="bold")
    box(ax, 2.92, 0.95, 0.95, 0.75, "the agent\n(video 05)", BLUE)
    box(ax, 1.58, 0.25, 0.95, 0.4, "limits, budget", RED, 0.06, size=7.5)
    box(ax, 2.92, 0.25, 0.95, 0.4, "log", GREY, size=7.5)
    box(ax, 4.45, 1.5, 0.98, 0.55, "the model\n(needs the key)", GREEN, size=7.5)
    box(ax, 4.45, 0.55, 0.98, 0.55, "weather,\nweb search", GREEN, size=7.5)
    arrow(ax, (1.0, 1.42), (1.58, 1.42), ORANGE)
    arrow(ax, (1.58, 1.2), (1.0, 1.2), ORANGE)
    arrow(ax, (2.53, 1.42), (2.92, 1.42), BLUE)
    arrow(ax, (2.92, 1.2), (2.53, 1.2), BLUE)
    arrow(ax, (3.87, 1.5), (4.45, 1.74), GREEN, "<|-|>")
    arrow(ax, (3.87, 1.1), (4.45, 0.86), GREEN, "<|-|>")
    arrow(ax, (2.05, 0.95), (2.05, 0.65), RED)
    arrow(ax, (3.39, 0.95), (3.39, 0.65), GREY)
    save(fig, "v15_02_parts")


def load():
    fig, ax = plt.subplots(figsize=(4.7, 1.9), layout="constrained")
    sizes = [1, 10, 30, 60]
    for path, color, shift, label in (("/ask_async", RED, -0.2, "async def"), ("/ask", BLUE, 0.2, "def")):
        xs, last = [], []
        for i, visitors in enumerate(sizes):
            runs = load_runs(path, visitors)
            if runs:
                xs.append(i + shift)
                last.append(median(b["seconds"][-1] for b in runs))
        bars = ax.bar(xs, last, width=0.38, color=color, label=label)
        ax.bar_label(bars, [f"{v:.1f}" for v in last], size=8, padding=1)
    ax.text(3 - 0.2, 1, "not tried", rotation=90, ha="center", va="bottom", size=7.5, color=RED)
    ax.set_xticks(range(4), [f"{n} at once" if n > 1 else "1 visitor" for n in sizes])
    ax.set_ylabel("last visitor waits, s", size=8)
    ax.set_ylim(0, 105)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper left", prop={"family": "DejaVu Sans Mono", "size": 8})
    save(fig, "v15_03_load")


def health():
    rows = [("async def, 30 visitors", "/ask_async", 30, "/health", RED), ("def, 30 visitors", "/ask", 30, "/health", BLUE),
            ("def, 60 visitors", "/ask", 60, "/health", BLUE)][::-1]
    fig, ax = plt.subplots(figsize=(4.6, 1.35), layout="constrained")
    values = [median(max(b["health"][probe]) for b in load_runs(path, n)) for _, path, n, probe, _ in rows]
    bars = ax.barh([r[0] for r in rows], values, color=[r[4] for r in rows], height=0.6)
    ax.bar_label(bars, [f"{v:.1f} s" if v >= 0.1 else "under 0.1 s" for v in values], padding=3, size=8)
    ax.axvline(60, color="black", lw=1, ls="--")
    ax.text(61, 0.5, "60 s: restart", size=8, va="center")
    ax.set_xlim(0, 105)
    ax.set_xlabel("slowest answer of /health, seconds", size=8)
    ax.tick_params(length=0)
    save(fig, "v15_04_health")


def answered_refused(ax, names, setups):
    for i, setup in enumerate(setups):
        runs = [b for b in read("v15_limits")["batches"] if b["setup"] == setup]
        answered = {sum(row["status"] == 200 for row in b["rows"]) for b in runs}
        if len(answered) != 1:
            raise RuntimeError(f"{setup}: the runs disagree: {answered}")
        n = answered.pop()
        y = len(setups) - 1 - i
        ax.barh(y, n, color=GREEN, height=0.6)
        ax.text(n / 2, y, f"{n} answered", ha="center", va="center", color="white", size=8)
        if n < 30:
            ax.barh(y, 30 - n, left=n, color=RED, height=0.6)
            ax.text(n + (30 - n) / 2, y, f"{30 - n} refused", ha="center", va="center", color="white", size=8)
    ax.set_yticks(range(len(setups)), names[::-1])
    ax.set_xlim(0, 30)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)


def places():
    fig, ax = plt.subplots(figsize=(4.4, 1.05), layout="constrained")
    answered_refused(ax, ["no limit", "10 places"], ["no limit", "10 at once"])
    save(fig, "v15_05_places")


def address():
    fig, ax = plt.subplots(figsize=(4.7, 1.05), layout="constrained")
    answered_refused(ax, ["the true address", "30 invented ones"],
                     ["10 a minute per visitor", "10 a minute per visitor, invented addresses"])
    save(fig, "v15_07_address")


def cap():
    rows = read("v15_cap")["crowd"]
    fig, ax = plt.subplots(figsize=(4.4, 1.2), layout="constrained")
    for y, name, label, color in ((1, "naive", "checks what is spent", RED), (0, "ours", "reserves first", GREEN)):
        runs = [r for r in rows if r["cap"] == name]
        spent = median(r["spent"] for r in runs)
        answered = int(median(sum(s == 200 for s in r["statuses"]) for r in runs))
        ax.barh(y, spent, color=color, height=0.6)
        ax.text(spent + 0.0005, y, f"\\${spent:.3f}, {answered} answers", va="center", size=8)
    ax.axvline(0.005, color="black", lw=1, ls="--")
    ax.text(0.0053, 0.5, "the cap: \\$0.005", size=8, va="center")
    ax.set_yticks([0, 1], ["reserves first", "checks what\nis spent"])
    ax.set_xlim(0, 0.041)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "v15_06_cap")


def container():
    fig, ax = canvas(2.95, 2.35)
    box(ax, 0.05, 1.42, 1.15, 0.88, "image\n\nLinux files\nPython, packages\ncode, command", GREY, 0.06, size=7.2)
    ax.add_patch(FancyBboxPatch((1.62, 0.95), 1.28, 1.35, boxstyle="round,pad=0,rounding_size=0.06", lw=1.2, ec=BLUE, fc="#EEF2FA"))
    ax.text(2.26, 2.22, "container", ha="center", va="top", size=7.8, weight="bold", color=BLUE)
    box(ax, 1.74, 1.5, 1.04, 0.42, "your app\nis running", GREEN, 0.12, size=7.2)
    ax.text(2.26, 1.3, "sees only\nthese files", ha="center", va="center", size=7.2, linespacing=1.2)
    arrow(ax, (1.2, 1.86), (1.62, 1.86), BLUE)
    ax.text(1.41, 1.93, "run", ha="center", va="bottom", size=7.2, color=BLUE)
    box(ax, 0.05, 0.05, 2.85, 0.42, "the machine and its kernel", GREY, 0.10, size=7.5)
    arrow(ax, (2.26, 0.47), (2.26, 0.95), ORANGE)
    ax.text(2.18, 0.71, "port 8000 leads inside", ha="right", va="center", size=7.2, color=ORANGE)
    save(fig, "v15_08_container")


def layers():
    fig, ax = canvas(4.4, 1.2)
    recipes = [("Recipe A", [("Linux, Python", 0), ("everything", 1), ("packages", 1)]),
               ("Recipe B", [("Linux, Python", 0), ("package list", 0), ("packages", 0), ("our code", 1)])]
    for i, (name, steps) in enumerate(recipes):
        y = 0.68 - i * 0.5
        ax.text(0.02, y + 0.17, name, size=8, va="center", weight="bold")
        for k, (label, again) in enumerate(steps):
            box(ax, 0.72 + k * 0.93, y, 0.87, 0.34, label, RED if again else GREY, 0.16 if again else 0.05, size=7.3)
    ax.text(0.72, 0.07, "made again", size=7.5, color=RED, va="center", weight="bold")
    ax.text(1.65, 0.07, "taken from the cache", size=7.5, color=GREY, va="center", weight="bold")
    save(fig, "v15_09_layers")


def crowd():
    # every dot is one real question; red = at least one tool call failed
    batches = read("v15_crowd")["batches"]
    sizes = sorted({b["visitors"] for b in batches})
    fig, ax = plt.subplots(figsize=(4.9, 1.95), layout="constrained")
    for i, visitors in enumerate(sizes):
        lines = [line for b in batches if b["visitors"] == visitors for line in b["log"]]
        for k, line in enumerate(lines):
            failed = bool(line["tool_errors"])
            x = i + 0.5 * ((k * 0.618) % 1 - 0.5)
            ax.plot(x, line["seconds"], "o", ms=3, color=RED if failed else BLUE, alpha=0.6, mew=0)
        middle = median(line["seconds"] for line in lines)
        ax.plot([i - 0.32, i + 0.32], [middle, middle], color="black", lw=1.5)
        ax.text(i + 0.34, middle, f"{middle:.1f} s", va="center", size=8)
    ax.plot([], [], "o", ms=4, color=BLUE, label="all tools answered")
    ax.plot([], [], "o", ms=4, color=RED, label="a tool failed")
    ax.set_xticks(range(len(sizes)), [f"{n} at once" if n > 1 else "1 visitor" for n in sizes])
    ax.set_xlim(-0.5, len(sizes) - 0.2)
    ax.set_ylabel("seconds to the answer", size=8)
    ax.set_ylim(0, 40)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    save(fig, "v15_10_crowd")


def connections():
    batches = [b for b in read("v15_connections")["batches"] if b["part"] == "counted"]
    fig, ax = plt.subplots(figsize=(4.7, 1.4), layout="constrained")
    for y, name in ((1, "new"), (0, "kept")):
        lines = [line for b in batches if b["connections"] == name for line in b["log"]]
        for k, line in enumerate(lines):
            failed = bool(line["tool_errors"])
            ax.plot(line["tool_seconds"], y + 0.5 * ((k * 0.618) % 1 - 0.5), "o", ms=3, color=RED if failed else BLUE, alpha=0.6, mew=0)
        middle = median(line["tool_seconds"] for line in lines)
        ax.plot([middle, middle], [y - 0.33, y + 0.33], color="black", lw=1.5)
    ax.plot([], [], "o", ms=4, color=BLUE, label="all tools answered")
    ax.plot([], [], "o", ms=4, color=RED, label="a tool failed")
    ax.set_yticks([0, 1], ["kept\nconnection", "new one\nevery time"])
    ax.set_ylim(-0.45, 1.8)
    ax.set_xlim(0)
    ax.set_xlabel("seconds spent in tools, per question", size=8)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncols=2)
    save(fig, "v15_12_connections")


def split():
    rows = read("v15_real")["rows"]
    models = [("real_oss", "gpt-oss-120b"), ("real_luna", "GPT-6 Luna"), ("real_sol", "GPT-6.1 Sol")]
    fig, ax = plt.subplots(figsize=(4.7, 1.35), layout="constrained")
    for i, (tag, name) in enumerate(models):
        logs = [r["log"] for r in rows if r["tag"] == tag and r["log"]["status"] == 200]
        y, left = len(models) - 1 - i, 0
        for key, color, label in (("model_seconds", BLUE, "the model"), ("tool_seconds", ORANGE, "the tools")):
            value = median(line[key] for line in logs)
            ax.barh(y, value, left=left, color=color, height=0.6, label=label if i == 0 else None)
            ax.text(left + value / 2, y, f"{value:.1f}", ha="center", va="center", size=8, color="white" if color == BLUE else "black")
            left += value
        slowest = max(line["seconds"] for line in logs)
        ax.text(left + 0.15, y, f"slowest: {slowest:.0f} s", va="center", size=8)
    ax.set_yticks(range(len(models)), [name for _, name in models][::-1])
    ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
    ax.set_xlabel("seconds, middle question", size=8)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "v15_11_split")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(CH / "logs" / "v15_figs.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)
    figures = {f.__name__: f for f in (coldopen, parts, load, health, places, cap, address, container, layers, crowd, split, connections)}
    for name in sys.argv[1:] or figures:
        figures[name]()
