"""Figures of deck 14 (14_cloud_platforms.tex), drawn at slide size.

  fig/v14_01_doors.pdf    list price of gpt-oss-120b at four doors        (reads results/v14_prices.json)
  fig/v14_02_jobs.pdf     clouds in job postings, by posting and company  (reads results/v14_jobs.json)
  fig/v14_03_boxes.pdf    subscription > resource group > resource > deployment (illustration)
  fig/v14_04_role.pdf     a key in .env against a role                    (illustration)
  fig/v14_05_day31.pdf    the first 30 days of a free Azure account       (illustration of Microsoft's rules)
  fig/v14_06_choose.pdf   which door, when                                (illustration)

Run from the repo root (~5 s):
    ./ma/.venv/Scripts/python.exe llms/07_cloud_platforms/py_src/v14_figs.py
"""
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

CH = Path(__file__).resolve().parents[1]
FIG, RESULTS = CH / "fig", CH / "results"
BLUE, RED, ORANGE, GREY, GREEN = "#1E46A0", "#C81E28", "#E6A01E", "#8A8A8A", "#008C46"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
FIG.mkdir(exist_ok=True)
(CH / "logs").mkdir(exist_ok=True)
log = logging.getLogger("v14_figs")


def save(fig, name):
    path = FIG / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None})       # same input, same file
    plt.close(fig)
    log.info(f"saved {path.name} ({path.stat().st_size / 1024:.0f} KB)")


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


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
    ax.text(x + w / 2, y + (h / 2 if va == "center" else h - 0.1), text, ha="center", va=va, size=size, weight=weight,
            linespacing=1.25)


def arrow(ax, a, b, color="black", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=9, lw=1.1, color=color, linestyle=ls,
                                 shrinkA=1, shrinkB=1))


def doors():
    p = load("v14_prices.json")
    m = "gpt-oss-120b"
    offers = p["openrouter"][m]
    cheap = min(offers, key=lambda o: o["input"] + o["output"])
    rows = [("OpenRouter, cheapest host", cheap), ("Google, global", p["google"][m]),
            ("Bedrock, Stockholm", p["bedrock"][m]), ("Azure, global", p["azure"][m]),
            ("Azure, EU only", p["azure"][m + ", EU data zone"])][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 1.85), sharey=True, layout="constrained")
    for ax, key, color in zip(axes, ("input", "output"), (BLUE, ORANGE)):
        values = [r[1][key] for r in rows]
        bars = ax.barh([r[0] for r in rows], values, color=color, height=0.62)
        ax.bar_label(bars, [f"{v:.2f}" if round(v, 2) == v else f"{v:g}" for v in values], padding=2, size=8)
        ax.set_xlim(0, max(values) * 1.22)
        ax.set_title(f"{key}, $ per 1M tokens", size=8, loc="left")
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
    save(fig, "v14_01_doors")


def jobs():
    g = load("v14_jobs.json")["groups"]["AM_core"]
    clouds = ["Azure", "AWS", "GCP"]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 1.5), layout="constrained")
    for ax, key, total, what in ((axes[0], "postings_naming", g["postings"], "postings"),
                                 (axes[1], "companies_naming", g["companies"], "companies")):
        values = [g[key][c] for c in clouds]
        bars = ax.bar(clouds, values, color=[BLUE, ORANGE, RED], width=0.6)
        ax.bar_label(bars, [f"{v}" for v in values], size=8, padding=1)
        ax.set_ylim(0, total)
        ax.set_yticks([0, total])
        ax.set_title(f"of {total} {what}", size=8, loc="left")
        ax.tick_params(length=0)
    save(fig, "v14_02_jobs")


def boxes():
    fig, ax = canvas(5.4, 2.0)
    box(ax, 0.05, 0.05, 3.45, 1.9, "subscription: the bill and its limits", GREY, 0.05, va="top")
    box(ax, 0.2, 0.15, 3.15, 1.5, "resource group: a folder you can delete at once", BLUE, 0.05, va="top")
    box(ax, 0.35, 0.25, 2.85, 1.1, "Foundry resource: address, keys, roles, region", ORANGE, 0.07, va="top")
    box(ax, 0.5, 0.35, 1.2, 0.62, "deployment\n\"my-agent-model\"", GREEN, 0.12)
    box(ax, 1.85, 0.35, 1.2, 0.62, "deployment\n\"test-eu\"", GREEN, 0.12)
    ax.text(3.7, 1.55, "Your code sends", size=8)
    ax.text(3.7, 1.32, "model=\"my-agent-model\"", size=8, family="DejaVu Sans Mono", color=GREEN)
    ax.text(3.7, 0.95, "The model behind it, its\nregion type, its quota and\nits filter belong to the\ndeployment.", size=8, va="top", linespacing=1.3)
    save(fig, "v14_03_boxes")


def role():
    fig, ax = canvas(5.4, 2.1)
    ax.text(0.05, 1.93, "With a key", size=8.5, weight="bold", color=RED)
    box(ax, 0.05, 1.22, 1.45, 0.55, "your code\n+ key in .env", RED)
    box(ax, 3.9, 1.22, 1.45, 0.55, "the model", GREY)
    arrow(ax, (1.5, 1.5), (3.9, 1.5), RED)
    ax.text(2.7, 1.56, "the key itself, every time", size=8, ha="center", va="bottom")
    ax.text(2.7, 1.42, "works for anyone who has it", size=8, ha="center", va="top", color=RED)
    ax.axhline(1.03, color="#CCCCCC", lw=0.8)
    ax.text(0.05, 0.86, "With a role", size=8.5, weight="bold", color=GREEN)
    box(ax, 0.05, 0.05, 1.45, 0.7, "your code\nno secret in it", GREEN)
    box(ax, 2.0, 0.5, 1.4, 0.4, "login service", BLUE)
    box(ax, 4.15, 0.05, 1.2, 0.7, "3. role list:\nmay this\nidentity call?", GREY, size=7.6)
    arrow(ax, (1.5, 0.66), (2.0, 0.76), BLUE, style="<|-|>")
    ax.text(3.45, 0.72, "1. log in,", size=7.6, ha="left", va="center", color=BLUE)
    ax.text(3.45, 0.58, "get a token", size=7.6, ha="left", va="center", color=BLUE)
    arrow(ax, (1.5, 0.27), (4.15, 0.27), GREEN)
    ax.text(2.7, 0.22, "2. the token: expires by itself", size=8, ha="center", va="top", color=GREEN)
    save(fig, "v14_04_role")


def day31():
    fig, ax = canvas(5.4, 1.75)
    x0, x30, x_end = 0.35, 3.75, 5.3
    ax.plot([x0, x30], [0.95, 0.95], color=GREEN, lw=5, solid_capstyle="butt")
    ax.plot([x30, x_end], [0.95, 0.95], color=RED, lw=5, solid_capstyle="butt")
    for x, label in ((x0, "day 0"), (x30, "day 30")):
        ax.plot([x, x], [0.83, 1.07], color="black", lw=1)
        ax.text(x, 1.12, label, ha="center", va="bottom", size=8, weight="bold")
    ax.text((x0 + x30) / 2, 0.8, "$200 credit, spending limit on:\nthe card is not charged", ha="center", va="top", size=8, color=GREEN, linespacing=1.3)
    ax.text((x30 + x_end) / 2 + 0.02, 0.8, "not upgraded:\neverything is disabled", ha="center", va="top", size=8, color=RED, linespacing=1.3)
    ax.text(2.05, 1.12, "used up earlier? the same happens earlier", ha="center", va="bottom", size=7.5, color=GREY)
    ax.text(0.05, 0.13, "\"Upgrade\" on any day keeps things running, keeps the rest of the credit until day 30,\nand removes the spending limit: from then on the card pays.", size=7.5, va="center", linespacing=1.3)
    save(fig, "v14_05_day31")


def choose():
    fig, ax = canvas(5.4, 2.15)
    rows = [("Learning, or a prototype", "OpenRouter: one key, many models, cheap hosts", BLUE),
            ("The company has a cloud contract", "that platform: one bill, its roles, its rules", ORANGE),
            ("The text must stay in the EU", "an EU deployment or region, not a \"global\" one", GREEN),
            ("The text may not leave the building", "your own server with an open model (later lecture)", RED)]
    for i, (left, right, color) in enumerate(rows):
        y = 1.68 - i * 0.54
        box(ax, 0.05, y, 2.15, 0.42, left, color, 0.10, size=7.8)
        arrow(ax, (2.2, y + 0.21), (2.5, y + 0.21), color)
        ax.text(2.55, y + 0.21, right, size=7.6, va="center")
    save(fig, "v14_06_choose")


if __name__ == "__main__":
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(CH / "logs" / "v14_figs.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)
    for draw in (doors, jobs, boxes, role, day31, choose):
        draw()
