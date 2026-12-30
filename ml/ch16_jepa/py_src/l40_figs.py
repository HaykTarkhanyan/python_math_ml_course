"""Figures of deck L40 (JEPA: world models and planning) that need no training. twm_*.pdf come from the tiny world model practical.

By-hand examples are recomputed with check(); paper numbers carry their source in the docstring.
Run (about 15 s; names on the command line draw only those):  ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/l40_figs.py
"""
import sys

import numpy as np

from jepa_common import (BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, T_BLUE, T_GREEN, T_GREY, T_ORANGE, T_RED,
                         arrow, box, canvas, check, clean, plt, save, setup_logging)

log = setup_logging("l40_figs")
W = 5.5


def hours():
    """V-JEPA 2 (Assran et al., 2025), abstract: over 1 million hours of video, under 62 hours of robot video."""
    fig, ax = plt.subplots(figsize=(4.8, 1.3)); fig.subplots_adjust(left=0.25, right=0.98, top=0.97, bottom=0.3)
    b = ax.barh(["robot, with actions", "internet, just watching"], [62, 1e6], color=[ORANGE, BLUE], height=0.55)
    ax.set_xscale("log"); ax.set_xlim(10, 2e9); ax.set_xticks([10, 1e3, 1e6]); ax.minorticks_off(); ax.set_xlabel("hours of video (log scale)")
    ax.bar_label(b, labels=["62 hours", "1,000,000 hours"], padding=4, fontsize=FS, fontweight="bold"); clean(ax)
    check("ratio", round(1e6 / 62, -3), 16000.0)
    save(fig, "l40_hours.pdf", log)


def two_stages():
    fig, ax = canvas(W, 1.95)
    ax.text(1.3, 1.82, "stage 1: only watch", ha="center", va="center", fontsize=FS, fontweight="bold")
    box(ax, 0.1, 1.05, 0.95, 0.5, "film with\nholes", fc=T_BLUE, ec=BLUE); arrow(ax, (1.05, 1.3), (1.3, 1.3)); box(ax, 1.3, 1.08, 0.75, 0.44, "encoder")
    ax.text(1.3, 0.72, "1,000,000 hours, no actions", ha="center", fontsize=FS, color=GREY)
    ax.plot([2.5, 2.5], [0.1, 1.85], color=LIGHT, lw=1, ls=":")
    ax.text(4.0, 1.82, "stage 2: add actions", ha="center", va="center", fontsize=FS, fontweight="bold")
    box(ax, 2.65, 1.05, 0.72, 0.5, "robot\nfilm", fc=T_BLUE, ec=BLUE); arrow(ax, (3.37, 1.3), (3.52, 1.3)); box(ax, 3.52, 1.08, 0.72, 0.44, "encoder\n(frozen)", fc=T_GREY)
    arrow(ax, (4.24, 1.3), (4.4, 1.3)); box(ax, 4.4, 1.08, 0.98, 0.44, "predictor", fc=T_RED, ec=RED)
    box(ax, 4.4, 0.42, 0.98, 0.36, "action $a_t$", fc=T_ORANGE, ec=ORANGE, fs=FS); arrow(ax, (4.89, 0.78), (4.89, 1.07), color=ORANGE, lw=1.4)
    ax.text(3.45, 0.55, "62 hours", ha="center", fontsize=FS, color=GREY); ax.text(4.89, 0.14, "guess for $s_{t+1}$", ha="center", fontsize=FS, color=RED)
    save(fig, "l40_stages.pdf", log)


def cem_by_hand():
    """One number to choose, a push a; the world model says the cup lands at 2a; the goal is at 10. Two rounds, computed here and printed on the slide."""
    r1 = np.array([1, 2, 4, 6, 7, 9.0]); goal = 10; land = 2 * r1; err = np.abs(land - goal)
    check("errors", err.tolist(), [8, 6, 2, 2, 4, 8]); best = np.sort(r1[np.argsort(err, kind="stable")[:3]])
    check("best three", best.tolist(), [4, 6, 7]); check("mean", round(best.mean(), 2), 5.67); check("spread", round(best.std(), 2), 1.25)
    r2 = np.array([3.7, 4.4, 5.2, 6.0, 6.7, 7.4]); e2 = np.abs(2 * r2 - goal); b2 = np.sort(r2[np.argsort(e2, kind="stable")[:3]])
    check("round 2 best", b2.tolist(), [4.4, 5.2, 6.0]); check("round 2 mean", round(b2.mean(), 2), 5.2); check("round 2 spread", round(b2.std(), 2), 0.65)
    fig, axes = plt.subplots(2, 1, figsize=(W, 1.9), sharex=True); fig.subplots_adjust(left=0.12, right=0.99, top=0.97, bottom=0.2, hspace=0.25)
    for ax, a, b, lab in ((axes[0], r1, best, "round 1"), (axes[1], r2, b2, "round 2")):
        ax.axvline(5, color=GREEN, lw=1.4); ax.axvspan(b.mean() - b.std(), b.mean() + b.std(), color=T_RED, lw=0)
        for v in a:
            on = v in b; ax.plot([v], [0], "o", ms=7, color=RED if on else "white", mec=RED if on else GREY)
            ax.text(v, 0.42, f"{2 * v:g}", ha="center", fontsize=FS, color=RED if on else GREY, fontweight="bold" if on else "normal")
        ax.set(ylim=(-0.6, 1), yticks=[]); ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=FS); ax.spines["left"].set_visible(False); clean(ax)
    axes[1].set_xlabel("push tried (dot) and where the model says the cup lands (number above)"); axes[1].set_xlim(0, 10)
    save(fig, "l40_cem_hand.pdf", log)


def greedy():
    """Schematic of why one goal picture is not enough: the distance to the goal must first grow."""
    fig, ax = plt.subplots(figsize=(3.4, 1.85)); fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.2)
    x = np.array([0, 1, 2, 3, 4, 5, 6]); y = np.array([5.0, 6.2, 7.0, 6.6, 4.6, 2.2, 0.4])
    xs = np.linspace(0, 6, 200); ys = np.interp(xs, x, y); k = np.ones(25) / 25; ys = np.convolve(np.pad(ys, 12, "edge"), k, "valid")
    ax.plot(xs, ys, color=INK, lw=1.8); ax.axhline(5, color=GREY, ls=":", lw=1)
    ax.text(2.0, 7.15, "reach back for the cup", ha="center", fontsize=FS_S); ax.text(5.2, 0.55, "cup placed", ha="right", fontsize=FS_S, color=GREEN); ax.text(0.05, 4.35, "start", fontsize=FS_S, color=GREY)
    ax.set(xlabel="time", ylabel="distance to goal picture", xticks=[], yticks=[], ylim=(0, 8)); clean(ax)
    save(fig, "l40_greedy.pdf", log)


def one_picture():
    """HWM (Zhang et al., 2026, arXiv 2604.03208v3), table 1: Franka arm, one goal picture, 50 trials per object, 35 for the drawer."""
    fig, ax = plt.subplots(figsize=(W, 1.85)); fig.subplots_adjust(left=0.09, right=0.99, top=0.97, bottom=0.14)
    g = ["place the cup", "place the box", "open or close a drawer"]; x = np.arange(3)
    for k, (lab, v, c) in enumerate((("V-JEPA 2-AC, one level", [0, 0, 30], LIGHT), ("the same model, two levels", [70, 60, 70], RED))):
        b = ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=c, label=lab); ax.bar_label(b, fmt="%d%%", padding=2, fontsize=FS, fontweight="bold")
    ax.set(xticks=x, xticklabels=g, ylim=(0, 108), ylabel="success (%)"); ax.legend(frameon=False, fontsize=FS, loc="upper center", ncol=2); clean(ax)
    save(fig, "l40_one_picture.pdf", log)


def physics():
    """IntPhys 2 (Bordes et al., 2025, arXiv 2506.09849), table 2, column Overall."""
    v = [("humans", 96.44, BLUE), ("V-JEPA 2", 57.51, RED), ("Gemini 2.5 Flash", 55.63, LIGHT), ("GPT-4o", 53.75, LIGHT), ("VideoMAE v2", 53.75, LIGHT), ("Cosmos 4B", 49.41, LIGHT)]
    fig, ax = plt.subplots(figsize=(3.65, 1.95)); fig.subplots_adjust(left=0.29, right=0.98, top=0.98, bottom=0.2)
    b = ax.barh([n for n, _, _ in v][::-1], [a for _, a, _ in v][::-1], color=[c for _, _, c in v][::-1], height=0.66)
    ax.bar_label(b, fmt="%.0f%%", padding=3, fontsize=FS, fontweight="bold"); ax.axvline(50, color=INK, ls=":", lw=1.2)
    ax.text(51, -0.93, "", fontsize=FS_S); ax.set(xlim=(0, 114), xlabel="right answers (%); dotted: guessing"); clean(ax)
    save(fig, "l40_physics.pdf", log)


def anchors():
    """The numbers the slides compute."""
    check("tokens of a long clip", 64 // 2 * (384 // 16) ** 2, 18432); check("steps", 4 + 10 + 4, 18); check("seconds", 18 * 16, 288); check("minutes", 288 / 60, 4.8)
    check("Cosmos minutes", 18 * 4, 72); check("depth error", round(1 - 0.350 / 0.642, 2), 0.45); check("parameters per GQA rival", 1.6 < 7, True)


if __name__ == "__main__":
    for draw in (hours, two_stages, cem_by_hand, greedy, one_picture, physics, anchors):
        if len(sys.argv) == 1 or draw.__name__ in sys.argv[1:]:
            draw()
