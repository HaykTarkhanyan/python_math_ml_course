"""Figures of L50 (world models you can watch), sections 4 to 6, and the arithmetic their slides print.

    ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l50_figs2.py            # all, ~35 s on a busy laptop
    ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l50_figs2.py ballfilm   # one or more by name

Needs results/l50_toys.json (l50_toys.py). First half of the deck and the drawing helpers: l50_figs.py.
"""
import sys
import time

import numpy as np

from l50_common import (BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, T_BLUE, T_GREEN, T_GREY, T_ORANGE, T_RED,
                        Rectangle, arrow, box, canvas, check, clean, load_json, plt, rect, save, setup_logging)
from l50_figs import W, wilson

log = setup_logging("l50_figs2")
DARK_ORANGE = "#7A4B00"


def table(ax, x, y, w, h, hand, cup=None, ec=BLUE, closed=False, lw=1.4, star=False):
    """A side view of a table: the robot's hand at hand = 0..1 along the table, a cup at cup = 0..1."""
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=ec, lw=lw))
    ax.add_patch(Rectangle((x, y), w, 0.16 * h, fc="#C9B79C", ec="none"))
    hx, cx = x + w * (0.1 + 0.8 * hand), None if cup is None else x + w * (0.1 + 0.8 * cup)
    if cup is not None:
        ax.add_patch(Rectangle((cx - 0.05 * w, y + 0.16 * h), 0.1 * w, 0.26 * h, fc=GREEN if star else "#8AA0B8", ec="none", zorder=3))
    g = 0.065 * w if closed else 0.1 * w
    ax.plot([hx, hx], [y + 0.97 * h, y + 0.6 * h], color=INK, lw=2.2, solid_capstyle="butt", zorder=4)
    ax.plot([hx - g, hx - g, hx + g, hx + g], [y + 0.3 * h, y + 0.6 * h, y + 0.6 * h, y + 0.3 * h], color=INK, lw=1.6, zorder=4)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=lw, zorder=5))


# ---------------------------------------------------------------- 4. from predicting to acting
def fig_threeways():
    fig, ax = canvas(W, 2.55)
    w, h = 0.62, 0.46
    y = 1.98
    ax.text(0.03, y + 0.23, "1. Try", fontsize=FS + 1, fontweight="bold", va="center")
    for i, (hand, ok) in enumerate(((0.2, 0), (0.95, 0), (0.55, 1))):
        x = 1.0 + i * 1.12
        box(ax, x, y + 0.09, 0.34, 0.28, "abc"[i], fc=T_ORANGE, ec=ORANGE, bold=True)
        table(ax, x + 0.4, y, w, h, hand, 0.55, RED, lw=2.0 if ok else 1.0)
    ax.text(4.42, y + 0.23, "a film per plan,\nkeep the best", fontsize=FS_S, va="center")
    y = 1.12
    ax.text(0.03, y + 0.23, "2. Read off", fontsize=FS + 1, fontweight="bold", va="center")
    for i, hand in enumerate((0.1, 0.33, 0.55)):
        table(ax, 1.0 + i * 0.84, y, w, h, hand, 0.55, BLUE if i == 0 else RED)
        if i:
            arrow(ax, (1.0 + i * 0.84 - 0.2, y + 0.23), (1.0 + i * 0.84 - 0.02, y + 0.23), RED, 1.0)
    box(ax, 3.58, y + 0.07, 0.72, 0.32, "motion", fc=T_ORANGE, ec=ORANGE, bold=True)
    arrow(ax, (3.32, y + 0.23), (3.56, y + 0.23), ORANGE, 1.0)
    ax.text(4.42, y + 0.23, "one good film\nand its motion", fontsize=FS_S, va="center")
    y = 0.26
    ax.text(0.03, y + 0.23, "3. Point", fontsize=FS + 1, fontweight="bold", va="center")
    table(ax, 1.0, y, w, h, 0.1, 0.55, BLUE)
    arrow(ax, (1.64, y + 0.23), (1.82, y + 0.23), RED, 1.0)
    table(ax, 1.84, y, w, h, 0.55, 0.55, GREEN, star=True)
    ax.text(2.15, y - 0.1, "goal picture", ha="center", va="center", fontsize=FS_S, color=GREEN)
    arrow(ax, (2.48, y + 0.23), (2.66, y + 0.23), GREY, 1.0)
    box(ax, 2.68, y + 0.07, 0.62, 0.32, "VLA", fc=T_GREY, ec=GREY, bold=True)
    arrow(ax, (3.32, y + 0.23), (3.56, y + 0.23), ORANGE, 1.0)
    box(ax, 3.58, y + 0.07, 0.72, 0.32, "motion", fc=T_ORANGE, ec=ORANGE, bold=True)
    ax.text(4.42, y + 0.23, "a goal picture,\nthe VLA moves", fontsize=FS_S, va="center")
    for yy in (1.77, 0.93):
        ax.plot([0.03, 5.45], [yy, yy], color=LIGHT, lw=0.7)
    save(fig, "l50_threeways.pdf", log)


def fig_readoff():
    px = [40, 48, 60, 60]
    check("moves, cm", [(b - a) / 4 for a, b in zip(px, px[1:])], [2.0, 3.0, 0.0])
    check("speed of the second move, cm/s", 3.0 * 5, 15.0)
    fig, ax = canvas(W, 1.75)
    w, h = 1.12, 0.84
    for i, p in enumerate(px):
        x = 0.05 + i * 1.43
        table(ax, x, 0.62, w, h, (p - 30) / 40, 0.75, BLUE if i == 0 else RED, closed=i == 3)
        ax.text(x + w / 2, 1.58, "real, now" if i == 0 else f"film, +{0.2 * i:.1f} s", ha="center", va="center", fontsize=FS_S,
                color=BLUE if i == 0 else RED, fontweight="bold")
        ax.text(x + w / 2, 0.49, f"hand at pixel {p}", ha="center", va="center", fontsize=FS_S)
        if i:
            t = ("+8 px = +2 cm", "+12 px = +3 cm", "0 cm, close")[i - 1]
            box(ax, x - 0.72, 0.05, 1.12, 0.29, t, fc=T_ORANGE, ec=ORANGE, bold=False)
    save(fig, "l50_readoff.pdf", log)


def fig_vlawam():
    fig, ax = canvas(W, 2.0)
    ax.set_ylim(0.09, 2.09)
    for y, name, seen, a, b in ((1.3, "VLA (L38)", "learned first from\npictures with text", None, "motion"),
                                (0.2, "world-action model", "learned first from\nvideo", "film", "motion")):
        table(ax, 0.05, y + 0.12, 0.72, 0.52, 0.15, 0.6, BLUE)
        ax.text(0.41, y + 0.02, '"take the cup"', ha="center", va="center", fontsize=FS_S)
        arrow(ax, (0.82, y + 0.38), (1.13, y + 0.38), BLUE, 1.1)
        box(ax, 1.16, y, 1.62, 0.76, "", fc=T_GREY, ec=GREY)
        ax.text(1.97, y + 0.55, name, ha="center", va="center", fontsize=FS, fontweight="bold")
        ax.text(1.97, y + 0.24, seen, ha="center", va="center", fontsize=FS_S)
        if a:
            arrow(ax, (2.81, y + 0.52), (3.13, y + 0.52), RED, 1.1)
            for i, hand in enumerate((0.3, 0.45, 0.6)):
                table(ax, 3.16 + i * 0.58, y + 0.3, 0.54, 0.44, hand, 0.6, RED, lw=1.1)
            ax.text(4.98, y + 0.52, "the film", fontsize=FS_S, color=RED, va="center")
            arrow(ax, (2.81, y + 0.1), (3.13, y + 0.1), ORANGE, 1.1)
            box(ax, 3.16, y - 0.08, 1.7, 0.29, "the motion, 1.6 s of it", fc=T_ORANGE, ec=ORANGE)
        else:
            arrow(ax, (2.81, y + 0.38), (3.13, y + 0.38), ORANGE, 1.1)
            box(ax, 3.16, y + 0.23, 1.7, 0.29, "the motion, a chunk of it", fc=T_ORANGE, ec=ORANGE)
    ax.plot([0.05, 5.45], [1.14, 1.14], color=LIGHT, lw=0.7)
    save(fig, "l50_vlawam.pdf", log)


def fig_reset():
    fig, ax = canvas(W, 1.72)
    w, h, xs = 0.6, 0.46, [0.05 + 0.69 * i for i in range(8)]
    rows = ((1.12, "dreams on", [0.1, 0.2, 0.32, 0.44, 0.56, 0.68, 0.8, 0.92], [0]), (0.22, "looks again", [0.1, 0.2, 0.28, 0.35, 0.42, 0.5, 0.55, 0.6], [0, 3, 6]))
    for y, _, hands, real in rows:
        for i, (x, hand) in enumerate(zip(xs, hands)):
            table(ax, x, y, w, h, hand, 0.6, BLUE if i in real else RED)
    ax.text(0.05, 1.65, "Only the first picture is real: every new one is built on dreams", fontsize=FS_S, va="center", color=RED, fontweight="bold")
    ax.text(0.05, 0.79, "DreamZero: after each motion, real pictures replace the dreamed ones", fontsize=FS_S,
            va="center", color=BLUE, fontweight="bold")
    for i in (0, 3, 6):
        ax.text(xs[i] + w / 2, 0.1, "real", ha="center", va="center", fontsize=FS_S, color=BLUE)
    save(fig, "l50_reset.pdf", log)


def fig_dzprogress():
    # Ye et al. 2026, Figures 8 and 9: average task progress, AgiBot G1, 80 rollouts per model and group
    check("seen ratio", 62.2 / 27.4, 2.27, 0.005)
    check("unseen ratio", 39.5 / 16.3, 2.42, 0.005)
    check("rollouts", (10 * 8, 20 * 2), (80, 40))
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    fig.subplots_adjust(0.13, 0.17, 0.99, 0.97)
    x = np.arange(2)
    for off, vals, c, n in ((-0.27, (8.4, 5.0), LIGHT, "GR00T N1.6"), (0, (27.4, 16.3), GREY, "pi-0.5"), (0.27, (62.2, 39.5), RED, "DreamZero")):
        ax.bar(x + off, vals, 0.26, color=c, label=n)
        for i, v in enumerate(vals):
            ax.text(i + off, v + 1.5, f"{v:g}", ha="center", fontsize=FS_S, fontweight="bold" if c == RED else "normal")
    ax.set_xticks(x, ["10 trained tasks,\nnew rooms and objects", "10 tasks it\nnever saw"])
    ax.set_yticks([0, 25, 50, 75], ["0%", "25%", "50%", "75%"])
    ax.set_ylim(0, 80)
    ax.legend(fontsize=FS_S, frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.03))
    clean(ax)
    save(fig, "l50_dzprogress.pdf", log)


def fig_dztrials():
    rows = [("pi-0.5", 3, 7.5, GREY), ("GR00T N1.6", 5, 12.5, GREY), ("DreamZero", 9, 22.5, RED)]       # Figure 9, DROID, 20 tasks x 2
    want = {"pi-0.5": (2.6, 19.9), "GR00T N1.6": (5.5, 26.1), "DreamZero": (12.3, 37.5)}
    fig, ax = plt.subplots(figsize=(5.0, 1.35))
    fig.subplots_adjust(0.17, 0.3, 0.98, 0.97)
    for i, (n, k, pct, c) in enumerate(rows):
        check(f"{n} of 40", 100 * k / 40, pct, 1e-9)
        lo, hi = wilson(k, 40)
        check(f"{n} Wilson", [round(100 * lo, 1), round(100 * hi, 1)], list(want[n]))
        ax.plot([100 * lo, 100 * hi], [i, i], color=c, lw=5, alpha=0.35, solid_capstyle="butt")
        ax.plot([pct], [i], "o", color=c, ms=5)
        ax.text(100 * hi + 1, i, f"{k} of 40 = {pct}%   (95% interval: {100 * lo:.0f} to {100 * hi:.0f}%)", va="center", fontsize=FS_S)
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlim(0, 85)
    ax.set_xticks([0, 10, 20, 30, 40], ["0%", "10%", "20%", "30%", "40%"])
    ax.set_xlabel("tasks finished completely, on 20 tasks with verbs it never saw", loc="left")
    clean(ax)
    save(fig, "l50_dztrials.pdf", log)


def fig_numbers():
    """Arithmetic printed on slides without a figure of its own."""
    check("chunk, s", 48 / 30, 1.6, 1e-9)
    check("speed-up", 5.7 / 0.15, 38.0, 1e-9)
    check("per second", 1 / 0.15, 6.7, 0.05)
    check("predictions per chunk", 1.6 / 0.15, 10.7, 0.05)
    check("wait without tricks", 5.7 - 1.6, 4.1, 1e-9)
    check("GR00T 2: real from 1% to 100%, points", 41 - 27, 14)
    check("Waymo: event once per 100M miles", 200e6 / 100e6, 2.0)
    check("miles by one car, 24 h at 30 mph", 100e6 / (30 * 24 * 365), 380, 1)
    check("1.01^70", 1.01 ** 70, 2.0, 0.01)
    check("1.01^1440 in millions", 1.01 ** 1440 / 1e6, 1.7, 0.04)
    check("one minute of film", 24 * 60, 1440)
    check("numbers per second, 720p", 1280 * 720 * 3 * 24 / 1e6, 66.4, 0.05)
    check("pi-0.7: dream per subgoal", (1.25, 4), (1.25, 4))
    check("Dreamer 4 ms per picture", 1000 / 21, 48, 0.5)
    check("IntPhys videos", 253 * 4, 1012)
    check("coin interval", 100 * 1.96 * (0.25 / 1012) ** 0.5, 3.1, 0.05)
    e = [1.0]
    for _ in range(9):
        e.append(1.1 * e[-1] + 1)
    check("e = 1.1 e + 1", [round(v, 1) for v in e], [1.0, 2.1, 3.3, 4.6, 6.1, 7.7, 9.5, 11.4, 13.6, 15.9])
    e = [1.0]
    for _ in range(9):
        e.append(0.5 * e[-1] + 1)
    check("e = 0.5 e + 1", round(e[-1], 1), 2.0)
    from scipy.stats import fisher_exact
    check("Fisher, 9 against 5 of 40", fisher_exact([[9, 31], [5, 35]])[1], 0.38, 0.005)
    se = (55.6 ** 2 + 51.1 ** 2) ** 0.5
    check("Doom, 1092 against 868, standard errors", ((1092 - 868), round(se), round(224 / se, 1)), (224, 76, 3.0))
    check("100 plans, s", 100 * 0.15, 15.0, 1e-9)
    check("labelled share, %", 100 * 100 / 2541, 4, 0.1)
    check("by hand, evolution", max((120, 90, 160, 100)), 160)
    check("Take Cover, solved, s", 750 / 2100 * 60, 21.4, 0.05)
    hot = lambda p, T: p ** (1 / T) / (p ** (1 / T) + (1 - p) ** (1 / T))
    check("shot at T = 1.15", hot(0.05, 1.15), 0.07, 0.005)
    check("shot at T = 0.1, x 1e13", hot(0.05, 0.10) * 1e13, 1.6, 0.05)
    log.info("numbers: all checks passed")


# ---------------------------------------------------------------- 5. is the film true?
def fig_growth():
    fig, ax = plt.subplots(figsize=(2.9, 2.15))
    fig.subplots_adjust(0.17, 0.18, 0.97, 0.97)
    n = np.arange(1, 11)
    for g, c, t in ((1.1, RED, "keeps 110%"), (1.0, INK, "keeps 100%"), (0.5, GREEN, "keeps 50%")):
        e = [1.0]
        for _ in range(9):
            e.append(g * e[-1] + 1)
        ax.plot(n, e, "o-", ms=3, lw=1.5, color=c)
        ax.text(10.15, e[-1], f"{e[-1]:.1f}", fontsize=FS_S, va="center", color=c, fontweight="bold")
        ax.text({1.1: 5.3, 1.0: 6.3, 0.5: 6.0}[g], {1.1: 9.6, 1.0: 5.0, 0.5: 2.7}[g], t, fontsize=FS_S, color=c, ha="right" if g > 1 else "left", va="center")
    ax.set_xlim(0.7, 11.6)
    ax.set_ylim(0, 17)
    ax.set_xticks([1, 5, 10])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("step")
    ax.set_ylabel("error, mm")
    clean(ax)
    save(fig, "l50_growth.pdf", log)


def fig_ballfilm():
    d = load_json("l50_toys.json")["ball"]
    real, dream, err = np.array(d["example_real"]), np.array(d["example_dream"]), d["example_error"]
    steps = [0, 10, 20, 40, 60, 100]
    fig, ax = canvas(W, 2.05)
    s = 0.74
    for j, t in enumerate(steps):
        x = 0.6 + j * 0.82
        for y, path, c, tint in ((1.08, real, BLUE, T_BLUE), (0.22, dream, RED, T_RED)):
            ax.add_patch(Rectangle((x, y), s, s, fc="white", ec=c, lw=1.4))
            r = 0.045
            fx, fy = x + r + path[:, 0] * (s - 2 * r), y + r + path[:, 1] * (s - 2 * r)
            a = max(0, t - 9)
            ax.plot(fx[a:t + 1], fy[a:t + 1], color=tint, lw=2.0, zorder=2, clip_on=True)
            ax.plot([fx[t]], [fy[t]], "o", ms=6, color=c, zorder=3)
        ax.text(x + s / 2, 1.94, f"step {t}" if t else "start", ha="center", va="center", fontsize=FS_S)
        ax.text(x + s / 2, 0.1, "error 0" if t == 0 else f"{100 * err[t]:.1f}%" if err[t] < 0.095 else f"{100 * err[t]:.0f}%",
                ha="center", va="center", fontsize=FS_S, color=RED, fontweight="bold")
    ax.text(0.03, 1.45, "real", fontsize=FS, color=BLUE, fontweight="bold", va="center")
    ax.text(0.03, 0.59, "dream", fontsize=FS, color=RED, fontweight="bold", va="center")
    check("sideways speed, real and dreamed, step 0 and 100", [round(abs(float(v)), 2) for v in (real[0, 2], real[100, 2], dream[0, 2], dream[100, 2])],
          [0.42, 0.42, 0.42, 0.11])
    log.info("ball example errors: " + ", ".join(f"{t}: {100 * err[t]:.2f}%" for t in steps))
    save(fig, "l50_ballfilm.pdf", log)


def fig_ballerror():
    d = load_json("l50_toys.json")["ball"]
    m, r = 100 * np.array(d["median_error"]), 100 * np.array(d["median_error_reset10"])
    for t, want in ((1, 0.10), (10, 1.0), (20, 2.6), (40, 18), (100, 44)):
        check(f"ball error at {t}", m[t], want, 0.35 if want > 1 else 0.035)
    check("always one step ahead, %", 100 * d["one_step_median"], 0.11, 0.005)
    check("random place, %", 100 * d["random_place_error"], 51, 0.5)
    check("reset worst median, %", r.max(), 1.15, 0.05)
    check("late dreamed steps, distance from legal, %", 100 * d["legal_step_median_late"], 0.18, 0.005)
    check("energy at 100", d["energy_change_median_pct"]["100"], 52, 0.5)
    check("energy at 10", d["energy_change_median_pct"]["10"], 1.2, 0.05)
    check("weights", (d["weights"], d["train_steps"], d["test_balls"]), (17_668, 40_000, 500))
    check("if errors only added up, %", 40 * 0.1, 4.0, 1e-9)
    fig, ax = plt.subplots(figsize=(3.6, 2.35))
    fig.subplots_adjust(0.18, 0.18, 0.97, 0.97)
    t = np.arange(1, 121)
    ax.plot(t, m[1:121], color=RED, lw=1.9)
    ax.plot(t, r[1:121], color=BLUE, lw=1.5)
    ax.axhline(100 * d["random_place_error"], color=GREY, lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(0.02, 160)
    ax.set_xlim(0, 121)
    ax.set_yticks([0.1, 1, 10, 100], ["0.1%", "1%", "10%", "100%"])
    ax.minorticks_off()
    for k in (10, 40, 100):
        ax.plot([k], [m[k]], "o", ms=4, color=RED)
        ax.text(k + 2 if k > 10 else 1.5, m[k] * (0.62 if k > 10 else 1.9), f"{m[k]:.1f}%" if k == 10 else f"{m[k]:.0f}%", fontsize=FS_S, color=RED,
                fontweight="bold", ha="left")
    ax.text(1, 75, "a ball put anywhere: 51%", fontsize=FS_S, color=GREY, va="center")
    ax.text(62, 5.6, "dreams on alone", fontsize=FS_S, color=RED, va="center", fontweight="bold")
    ax.text(20, 0.036, "gets one real state every 10 steps", fontsize=FS_S, color=BLUE, va="center", fontweight="bold")
    ax.set_xlabel("steps ahead")
    ax.set_ylabel("distance from the real ball")
    clean(ax)
    save(fig, "l50_ballerror.pdf", log)


def fig_memory():
    rows = [("GR00T 2 (2026), robot", 0.8, "0.8 s", "paper"), ("Genie 1 (2024), games", 1.6, "1.6 s", "paper"),
            ("DreamZero (2026), robot", 6.6, "6.6 s", "paper"), ("Dreamer 4 (2025), Minecraft", 9.6, "9.6 s", "paper"),
            ("Genie 3 (2025), any world", 60, "about 1 minute", "company")]
    check("DreamZero frames", 33 / 5, 6.6, 1e-9)
    check("Dreamer 4 context", 192 / 20, 9.6, 1e-9)
    fig, ax = plt.subplots(figsize=(4.9, 1.6))
    fig.subplots_adjust(0.34, 0.24, 0.98, 0.98)
    for i, (n, v, t, src) in enumerate(rows):
        ax.barh(i, v, color=RED if src == "paper" else T_RED, ec=RED, lw=0.8, height=0.62)
        ax.text(v * 1.08, i, t, va="center", fontsize=FS_S, fontweight="bold")
    ax.set_yticks(range(5), [r[0] for r in rows])
    ax.set_xscale("log")
    ax.set_xlim(0.4, 700)
    ax.set_xticks([1, 10, 60], ["1 s", "10 s", "1 min"])
    ax.minorticks_off()
    ax.set_xlabel("how far back it can look")
    clean(ax)
    save(fig, "l50_memory.pdf", log)


def fig_pairs():
    fig, ax = canvas(W, 1.95)
    w, h = 1.62, 0.74

    def scene(x, y, wall, through, ok):
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=GREY, lw=1.0))
        ax.add_patch(Rectangle((x, y), w, 0.1, fc="#C9B79C", ec="none"))
        if wall:
            ax.add_patch(Rectangle((x + 0.52 * w, y + 0.1), 0.09, 0.4, fc="#A3512E", ec="none", zorder=4))
        xs = [0.1, 0.28, 0.46] + ([0.68, 0.86] if through else [])
        for i, f in enumerate(xs):
            ax.plot([x + f * w], [y + 0.18], "o", ms=7.5, color=INK, alpha=0.25 + 0.75 * (i + 1) / len(xs), mec="none", zorder=5)
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=GREEN if ok else RED, lw=1.6, zorder=6))
        ax.text(x + w - 0.05, y + h - 0.11, "possible" if ok else "impossible", ha="right", va="center", fontsize=FS_S, fontweight="bold",
                color=GREEN if ok else RED)

    ax.text(1.95, 1.84, "the ball stops", ha="center", va="center", fontsize=FS, fontweight="bold")
    ax.text(3.95, 1.84, "the ball rolls on", ha="center", va="center", fontsize=FS, fontweight="bold")
    ax.text(0.05, 1.32, "a brick is\nin the way", fontsize=FS, va="center")
    ax.text(0.05, 0.42, "nothing is\nin the way", fontsize=FS, va="center")
    scene(1.14, 0.95, True, False, True)
    scene(3.14, 0.95, True, True, False)
    scene(1.14, 0.05, False, False, False)
    scene(3.14, 0.05, False, True, True)
    save(fig, "l50_pairs.pdf", log)


def fig_intphys():
    # Bordes et al. 2025, Table 2, column Overall (main set, 1,012 videos)
    rows = [("Cosmos-4B (2025)", 49.41, RED), ("Qwen-VL 2.5", 52.27, LIGHT), ("Gemini 1.5 Pro", 52.27, LIGHT), ("GPT-4o", 53.75, LIGHT), ("V-JEPA", 53.75, LIGHT),
            ("VideoMAEv2", 53.75, RED), ("Gemini 2.5 Flash", 55.63, LIGHT), ("V-JEPA 2 (2025)", 57.51, LIGHT), ("people", 96.44, BLUE)]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    fig.subplots_adjust(0.31, 0.16, 0.97, 0.98)
    for i, (n, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.7)
        ax.text(max(v, 50) + 2, i, f"{v:.1f}%", va="center", fontsize=FS_S, fontweight="bold" if c == BLUE else "normal")
    ax.axvline(50, color=INK, lw=1.0, ls="--")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 50, 100], ["0%", "coin: 50%", "100%"])
    ax.set_xlabel("judged correctly, 1,012 videos")
    clean(ax)
    save(fig, "l50_intphys.pdf", log)


def fig_dreamreal():
    # NVIDIA, GR00T 2 whitepaper (Nov 2026), section C.1.5: success on 72 tasks, four models that saw 0, 1, 10, 100% of the human video
    film, robot = [30, 33, 38, 51], [18, 27, 28, 41]
    check("film minus robot", [a - b for a, b in zip(film, robot)], [12, 6, 10, 10])
    check("robot episodes per model", 72 * 3, 216)
    check("films per model", 72 * 3 * 10, 2160)
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    fig.subplots_adjust(0.14, 0.18, 0.97, 0.97)
    x = np.arange(4)
    ax.plot(x, film, "o-", color=RED, lw=1.8, ms=4)
    ax.plot(x, robot, "o-", color=BLUE, lw=1.8, ms=4)
    for i in range(4):
        ax.text(i, film[i] + 2.4, f"{film[i]}%", ha="center", fontsize=FS_S, color=RED, fontweight="bold")
        ax.text(i, robot[i] - 4.6, f"{robot[i]}%", ha="center", fontsize=FS_S, color=BLUE, fontweight="bold")
    ax.text(0.0, 47, "success in the model's own film", fontsize=FS_S, color=RED, fontweight="bold")
    ax.text(0.95, 14.5, "success on the real robot", fontsize=FS_S, color=BLUE, fontweight="bold")
    ax.set_xticks(x, ["none", "1%", "10%", "all"])
    ax.set_xlabel("human video the model learned from")
    ax.set_ylim(8, 59)
    ax.set_yticks([20, 40], ["20%", "40%"])
    ax.set_xlim(-0.3, 3.3)
    clean(ax)
    save(fig, "l50_dreamreal.pdf", log)


# ---------------------------------------------------------------- 6. gain and price
def fig_sizes():
    big, d4, small = 1280 * 720 * 3, 640 * 360 * 3, 224 * 224 * 3
    check("720p", big, 2_764_800)
    check("Dreamer 4 picture", d4, 691_200)
    check("Dreamer 4 code", 512 * 16, 8_192)
    check("224 picture", small, 150_528)
    check("Dreamer 4 ratio", d4 / 8192, 84, 0.5)
    check("LeWorldModel ratio", small / 192, 784.0)
    check("code against code", 8192 / 192, 43, 0.5)
    rows = [("what you used to cross the street", 4, GREEN, "4"), ("its code, latent", 192, RED, "192"),
            ("a picture for LeWorldModel, 224 x 224", small, BLUE, "150,528"), ("its code, to be drawn again", 8192, RED, "8,192"),
            ("a picture for Dreamer 4, 640 x 360", d4, BLUE, "691,200"), ("a picture of Genie 3, 1280 x 720", big, BLUE, "2,764,800")]
    fig, ax = plt.subplots(figsize=(5.4, 1.95))
    fig.subplots_adjust(0.41, 0.2, 0.99, 0.98)
    ys = [0, 1.25, 2.05, 3.3, 4.1, 5.35]
    for y, (n, v, c, t) in zip(ys, rows):
        ax.barh(y, v, color=c, height=0.66)
        ax.text(v * 1.2, y, t, va="center", fontsize=FS_S, fontweight="bold")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xscale("log")
    ax.set_xlim(1, 6e7)
    ax.set_xticks([1, 100, 10_000, 1_000_000], ["1", "100", "10,000", "1 million"])
    ax.minorticks_off()
    ax.set_xlabel("numbers per picture (each mark is 100 times more)")
    clean(ax)
    save(fig, "l50_sizes.pdf", log)


FIGS = {k[4:]: v for k, v in list(globals().items()) if k.startswith("fig_")}

if __name__ == "__main__":
    t0 = time.time()
    failed = []
    for name in (sys.argv[1:] or FIGS):                        # draw them all, then fail loudly with the full list
        try:
            FIGS[name]()
        except ValueError as e:
            log.error(f"{name}: {e}")
            failed.append(name)
    log.info(f"done in {time.time() - t0:.0f}s")
    if failed:
        raise SystemExit(f"FAILED: {failed}")
