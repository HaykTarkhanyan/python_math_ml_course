"""L49: all figures of the deck, drawn at slot size. Reads results/l49_toys.json and results/l49_numbers.json.

Colours of the block: blue = real / observed, red = predicted / imagined (a simulator), orange = action, green = goal.
Run from the repo root:  ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l49_figs.py [name ...]
Runtime: about 90 s for all figures (measured 2026-12-30).
"""
import sys
import time

import numpy as np
from matplotlib.patches import Circle, Polygon

from l49_common import (BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, T_BLUE, T_GREEN, T_GREY, T_ORANGE, T_RED, arrow, box,
                        canvas, check, clean, load_json, plt, rect, save, setup_logging)

log = setup_logging("l49_figs")
OR_D = "#9A6400"                                             # orange text that stays readable on white


def txt(ax, x, y, s, fs=FS_S, color=INK, ha="center", va="center", bold=False, **kw):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, fontweight="bold" if bold else "normal", **kw)


def line(ax, xs, ys, color=INK, lw=1.4, **kw):
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", **kw)


# ---------------------------------------------------------------- small drawings
def car(ax, x, y, s=1.0, color=BLUE):
    ax.add_patch(Polygon([(x - .32 * s, y), (x + .32 * s, y), (x + .32 * s, y + .10 * s), (x + .18 * s, y + .12 * s),
                          (x + .10 * s, y + .22 * s), (x - .14 * s, y + .22 * s), (x - .22 * s, y + .12 * s), (x - .32 * s, y + .10 * s)],
                         closed=True, facecolor=color, edgecolor=color, lw=0.5))
    for dx in (-.18, .18):
        ax.add_patch(Circle((x + dx * s, y), .065 * s, facecolor=INK, edgecolor="white", lw=0.6))


def arm(ax, x, y, s=1.0, color=BLUE):
    rect(ax, x - .28 * s, y - .06 * s, .24 * s, .07 * s, color, color)
    line(ax, [x - .16 * s, x - .20 * s, x + .06 * s, x + .20 * s], [y, y + .26 * s, y + .36 * s, y + .16 * s], color, 3 * s)
    for px, py in ((x - .20 * s, y + .26 * s), (x + .06 * s, y + .36 * s)):
        ax.add_patch(Circle((px, py), .035 * s, facecolor="white", edgecolor=color, lw=1))
    line(ax, [x + .15 * s, x + .16 * s], [y + .13 * s, y + .05 * s], color, 1.6 * s)
    line(ax, [x + .25 * s, x + .26 * s], [y + .13 * s, y + .05 * s], color, 1.6 * s)
    line(ax, [x + .15 * s, x + .25 * s], [y + .145 * s, y + .145 * s], color, 1.6 * s)


def human(ax, x, y, s=1.0, color=BLUE):
    ax.add_patch(Circle((x, y + .42 * s), .055 * s, facecolor=color, edgecolor=color))
    line(ax, [x, x], [y + .34 * s, y + .16 * s], color, 4 * s)
    line(ax, [x - .15 * s, x - .11 * s, x, x + .11 * s, x + .17 * s], [y + .18 * s, y + .29 * s, y + .33 * s, y + .27 * s, y + .31 * s], color, 2 * s)
    line(ax, [x - .10 * s, x - .06 * s, x, x + .06 * s, x + .10 * s], [y - .05 * s, y + .06 * s, y + .16 * s, y + .06 * s, y - .05 * s], color, 2.3 * s)


def drone(ax, x, y, s=1.0, color=BLUE):
    line(ax, [x - .22 * s, x + .22 * s], [y + .18 * s, y + .18 * s], color, 2.2 * s)
    rect(ax, x - .07 * s, y + .11 * s, .14 * s, .10 * s, color, color)
    for dx in (-.22, .22):
        line(ax, [x + dx * s, x + dx * s], [y + .18 * s, y + .25 * s], color, 1.4 * s)
        line(ax, [x + (dx - .12) * s, x + (dx + .12) * s], [y + .25 * s, y + .25 * s], color, 1.6 * s)


def belt(ax, x, y, s=1.0, color=BLUE):
    rect(ax, x - .32 * s, y + .02 * s, .64 * s, .05 * s, color, color)
    for dx in (-.26, 0, .26):
        ax.add_patch(Circle((x + dx * s, y - .02 * s), .035 * s, facecolor="white", edgecolor=color, lw=1))
    for dx in (-.20, .04):
        rect(ax, x + dx * s, y + .08 * s, .14 * s, .12 * s, T_BLUE, color)
    line(ax, [x + .28 * s, x + .28 * s], [y + .07 * s, y + .34 * s], color, 1.4 * s)
    line(ax, [x + .28 * s, x + .13 * s], [y + .34 * s, y + .34 * s], color, 1.4 * s)
    rect(ax, x + .08 * s, y + .28 * s, .08 * s, .06 * s, color, color)


# ---------------------------------------------------------------- figures
def landscape():
    fig, ax = canvas(4.3, 1.80)                              # slot: 0.78 of the text width
    ax.set_xlim(0, 5.5)
    ax.set_ylim(0, 2.30)
    xs = np.linspace(0, 5.5, 600)

    def bump(c, w, h):
        return h * np.exp(-((xs - c) / w) ** 2)
    land = 0.28 + bump(1.72, .38, .52) + bump(2.55, .36, .72) + bump(3.5, .40, 1.28) + bump(4.45, .36, 1.42) + bump(5.25, .36, 1.18)
    water = 0.98
    ax.fill_between(xs, 0, land, color="#D9D3C7", lw=0)
    ax.fill_between(xs, land, water, where=land < water, color="#8FB3E8", lw=0, alpha=.85)
    ax.plot(xs, land, color="#7A6F5D", lw=1)
    ax.plot(xs, np.where(land < water, water, np.nan), color=BLUE, lw=1.2)
    for x, y, s in ((0.42, .14, "arithmetic"), (1.62, .14, "rote memorization")):
        txt(ax, x, y, s, FS_S)
    txt(ax, 1.74, .53, "theorem\nproving", FS_S)
    txt(ax, 2.55, .62, "chess\nplaying", FS_S)
    for x, y, s in ((3.47, 1.64, "locomotion"), (4.40, 1.80, "hand-eye\ncoordination"), (5.06, 1.52, "social\ninteraction")):
        txt(ax, x, y, s, FS_S, bold=True, va="bottom")
    txt(ax, .66, 1.16, "what computers can do:\nthe water rises", FS_S, BLUE, ha="left")
    arrow(ax, (.55, 1.0), (.55, 1.32), BLUE, 1.4)
    save(fig, "l49_landscape.pdf", log)


def machines():
    fig, ax = canvas(5.5, 2.3)
    cards = [("car", car, "steer, gas, brake", "a crash"), ("robot arm", arm, "each joint and\nthe gripper", "a broken cup"),
             ("humanoid", human, "dozens of joints", "a fall"), ("drone", drone, "4 rotor speeds", "a crash"),
             ("factory line", belt, "belts, arms,\ngates", "a stopped line")]
    w = 1.04
    for i, (name, f, out, bad) in enumerate(cards):
        x = .03 + i * (w + .06)
        box(ax, x, .03, w, 2.24, "", fc="white", ec=LIGHT)
        txt(ax, x + w / 2, 2.10, name, FS, bold=True)
        f(ax, x + w / 2, 1.40, 1.05)
        txt(ax, x + w / 2, 1.14, "output", FS_S, OR_D, bold=True)
        txt(ax, x + w / 2, .88, out, FS_S)
        txt(ax, x + w / 2, .52, "if it is wrong", FS_S, GREY, bold=True)
        txt(ax, x + w / 2, .30, bad, FS_S)
    save(fig, "l49_machines.pdf", log)


def two_agents():
    fig, ax = canvas(5.5, 2.15)
    for y0, title, steps, cols, back in (
            (1.13, "The agent of video 05", ["calls the\nwrong tool", "reads the\nerror message", "tries again", "right answer"],
             [T_ORANGE, T_GREY, T_ORANGE, T_GREEN], True),
            (.03, "A gripper with a glass", ["closes too\nlittle", "the glass\nslips", "the glass is\non the floor", "there is no\n\"try again\""],
             [T_ORANGE, T_BLUE, T_BLUE, T_RED], False)):
        txt(ax, .05, y0 + .90, title, FS, bold=True, ha="left")
        for i, (s, c) in enumerate(zip(steps, cols)):
            x = .05 + i * 1.40
            box(ax, x, y0 + .12, 1.14, .56, s, fc=c, ec=GREY)
            if i < 3:
                arrow(ax, (x + 1.15, y0 + .40), (x + 1.39, y0 + .40), INK)
    save(fig, "l49_two_agents.pdf", log)


def metres():
    m = load_json("l49_numbers.json")["metres"]
    rows = [("racing drone Swift (2023), 40 ms", m["drone"], BLUE), ("a computer with a 100 ms delay", m["tenth"], GREY),
            ("expert drone pilots, 220 ms", m["pilot"], BLUE), ("the model of our voice bot, first word: 0.62 s", m["llm"], RED),
            ("the same with one weather call: 2.97 s", m["tool"], RED)]
    for (n, v, _), want in zip(rows, (0.6, 1.4, 3.1, 8.6, 41.2)):
        check(n, round(v, 1), want)
    fig, ax = plt.subplots(figsize=(5.5, 1.85))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=.62)
    for yy, r in zip(y, rows):
        ax.text(r[1] + .5, yy, f"{r[1]:.1f} m", va="center", fontsize=FS)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=FS_S)
    ax.set_xlim(0, 50)
    ax.set_xlabel("metres driven at 50 km/h before anything happens")
    clean(ax)
    fig.tight_layout(pad=.3)
    save(fig, "l49_metres.pdf", log)


def loop():
    fig, ax = canvas(5.5, 1.95)
    box(ax, .05, 1.12, 1.10, .62, "SENSE\ncameras, joints", fc=T_BLUE, ec=BLUE, fs=FS)
    box(ax, 2.15, 1.12, 1.20, .62, "THINK\nwhere am I?\nwhat now?", fc=T_GREY, ec=GREY, fs=FS_S)
    box(ax, 4.35, 1.12, 1.10, .62, "ACT\nmotors, brakes", fc=T_ORANGE, ec=ORANGE, fs=FS)
    box(ax, 1.30, .08, 2.90, .50, "THE WORLD   it moves on, with or without you", fc="white", ec=INK, fs=FS_S)
    arrow(ax, (1.16, 1.43), (2.14, 1.43), BLUE, 1.6, ms=10)
    arrow(ax, (3.36, 1.43), (4.34, 1.43), ORANGE, 1.6, ms=10)
    line(ax, [4.90, 4.90], [1.11, .33], ORANGE, 1.6)
    arrow(ax, (4.90, .33), (4.21, .33), ORANGE, 1.6, ms=10)
    line(ax, [1.29, .60], [.33, .33], BLUE, 1.6)
    arrow(ax, (.60, .33), (.60, 1.11), BLUE, 1.6, ms=10)
    txt(ax, 1.65, 1.60, "observation $o_t$", FS_S, BLUE)
    txt(ax, 3.85, 1.60, "action $a_t$", FS_S, OR_D)
    save(fig, "l49_loop.pdf", log)


def sensors():
    cols = ["darkness", "fog, heavy\nrain", "exact\ndistance", "speed of\nother cars", "reading a\nsign"]
    rows = ["camera", "lidar", "radar"]
    val = [[0, 0, 1, 1, 2], [2, 0, 2, 1, 0], [2, 2, 1, 2, 0]]
    names, fc = ["weak", "partly", "good"], [T_RED, T_ORANGE, T_GREEN]
    fig, ax = canvas(5.5, 1.72)
    for j, c in enumerate(cols):
        txt(ax, 1.37 + j * .90, 1.52, c, FS_S, bold=True)
    for i, r in enumerate(rows):
        y = .92 - i * .44
        txt(ax, .10, y + .20, r, FS, ha="left", bold=True)
        for j in range(5):
            box(ax, .95 + j * .90, y + .01, .85, .39, names[val[i][j]], fc=fc[val[i][j]], ec="white", fs=FS_S)
    save(fig, "l49_sensors.pdf", log)


def open_closed():
    xo, xc = [0.0], [0.0]
    for _ in range(10):
        xo.append(xo[-1] + .9)
        xc.append(xc[-1] + .9 * .5 * (10 - xc[-1]))
    check("open", round(xo[-1], 2), 9.0)
    check("closed", round(xc[-1], 2), 9.97)
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    ax.axhline(10, color=GREEN, lw=1.4)
    ax.text(.1, 10.25, "goal: 10 m", color=GREEN, fontsize=FS_S)
    ax.plot(xo, "o--", color=GREY, ms=3, lw=1.1)
    ax.plot(xc, "o-", color=BLUE, ms=3, lw=1.4)
    ax.text(10, 5.6, "eyes closed:\nstops at 9.0 m", fontsize=FS_S, color=GREY, ha="right", va="top")
    ax.text(3.2, 6.1, "looks after\nevery step", fontsize=FS_S, color=BLUE, ha="left")
    ax.set_ylim(0, 11.6)
    ax.set_xlabel("step")
    ax.set_ylabel("position (m)")
    clean(ax)
    fig.tight_layout(pad=.3)
    save(fig, "l49_open_closed.pdf", log)


def gain():
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.75))
    for ax, k, t in zip(axs, (.5, 1.5, 2.5), ("K = 0.5: walks in", "K = 1.5: overshoots", "K = 2.5: runs away")):
        x = [0.0]
        for _ in range(6):
            x.append(x[-1] + k * (10 - x[-1]))
        ax.axhline(10, color=GREEN, lw=1.3)
        ax.plot(x, "o-", color=BLUE, ms=3, lw=1.3)
        ax.set_title(t, fontsize=FS_S + .5)
        ax.set_xlabel("step")
        ax.set_xticks([0, 2, 4, 6])
        if k < 2:
            ax.set_ylim(-1, 17)
        clean(ax)
    axs[0].set_ylabel("position (m)")
    axs[0].text(6, 10.5, "goal", color=GREEN, fontsize=FS_S, ha="right")
    fig.tight_layout(pad=.3, w_pad=.8)
    save(fig, "l49_gain.pdf", log)


def pid():
    d = load_json("l49_toys.json")["pid"]
    t = np.arange(len(d["P"]["x"])) * .01
    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    ax.axhline(1, color=GREEN, lw=1.4)
    ax.plot(t, d["P"]["x"], color=LIGHT, lw=1.2)
    ax.plot(t, d["PD"]["x"], color=ORANGE, lw=1.6)
    ax.plot(t, d["PID"]["x"], color=BLUE, lw=1.8)
    ax.text(8.1, 1.0, "goal", color=GREEN, fontsize=FS_S, va="center")
    ax.text(6.0, .10, "P alone: swings", color=GREY, fontsize=FS_S, ha="center", va="center", bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.text(8.1, .5, "P + D", color=OR_D, fontsize=FS_S, va="center")
    ax.text(2.6, 1.17, "P + I + D", color=BLUE, fontsize=FS_S)
    ax.set_xlim(0, 8)
    ax.set_ylim(-.05, 1.3)
    ax.set_xlabel("seconds")
    ax.set_ylabel("position (m)")
    clean(ax)
    fig.tight_layout(pad=.3, rect=(0, 0, .90, 1))
    save(fig, "l49_pid.pdf", log)


def simreal():
    rows = [("hand-chosen\nrandomness", 42.5, 2.7), ("automatic,\nsame time", 40.5, 13.3), ("automatic, trained\nmuch longer", 46.7, 32.0)]
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    x = np.arange(3)
    a = ax.bar(x - .2, [r[1] for r in rows], .38, color=RED, label="in the simulator")
    b = ax.bar(x + .2, [r[2] for r in rows], .38, color=BLUE, label="on the real hand")
    ax.bar_label(a, fmt="%.1f", fontsize=FS_S, padding=1)
    ax.bar_label(b, fmt="%.1f", fontsize=FS_S, padding=1)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=FS_S)
    ax.set_ylabel("turns in a row (of 50)")
    ax.set_ylim(0, 66)
    ax.legend(fontsize=FS_S, frameon=False, loc="upper left", ncols=2, columnspacing=1, handlelength=1.2, borderaxespad=0)
    clean(ax)
    fig.tight_layout(pad=.3)
    save(fig, "l49_simreal.pdf", log)


def puck():
    fig, ax = canvas(5.5, 1.24)
    x0, s = .50, 1.62

    def px(m):
        return x0 + m * s
    line(ax, [px(0), px(2.8)], [.25, .25], GREY, 1.2)
    for m in (0, .5, 1, 1.5, 2, 2.5):
        line(ax, [px(m), px(m)], [.20, .25], GREY, .8)
        txt(ax, px(m), .10, f"{m:g} m", FS_S, GREY)
    line(ax, [px(2), px(2)], [.25, 1.06], GREEN, 1.4)
    txt(ax, px(2), 1.15, "goal", FS_S, GREEN, bold=True)
    for m, mu, c, lab in ((2.0, .20, RED, "simulator"), (1.6, .25, BLUE, "real, rougher"), (2.5, .16, BLUE, "real, smoother")):
        check("puck", round(2.8 ** 2 / (2 * mu * 9.8), 9), m)
        ax.add_patch(Circle((px(m), .34), .085, facecolor=c, edgecolor=c))
        if m == 2.0:
            txt(ax, px(m) + .10, .88, f"{lab}\nfriction {mu:.2f}", FS_S, c, ha="left")
        else:
            txt(ax, px(m) + (-.12 if m < 2 else .10), .56, f"{lab}\nfriction {mu:.2f}", FS_S, c, ha="right" if m < 2 else "left")
    arrow(ax, (px(0), .34), (px(.62), .34), ORANGE, 2, ms=11)
    txt(ax, px(0), .52, "push: 2.8 m/s", FS_S, OR_D, ha="left")
    save(fig, "l49_puck.pdf", log)


def dream():
    d = load_json("l49_toys.json")["dream"]
    b = np.array(d["one"]["grid_b"])
    m = b <= 8
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    for k, c, ls in (("one", GREY, "--"), ("many", BLUE, "-")):
        p = d[k]["path_low"]
        ax.plot(np.arange(len(p)) * .01, p, color=c, ls=ls, lw=1.6)
    n = len(d["one"]["path_low"]) - 1
    ax.plot([n * .01], [1.10], "x", color=RED, ms=7, mew=2)
    ax.axhline(1.10, color=INK, lw=1.6)
    ax.axhline(1.0, color=GREEN, lw=1.2)
    ax.text(1.95, 1.115, "wall", fontsize=FS_S, ha="right", va="bottom")
    ax.text(1.95, .985, "goal", fontsize=FS_S, ha="right", va="top", color=GREEN)
    ax.set_xlim(0, 2)
    ax.set_ylim(.0, 1.25)
    ax.set_title("a slippery floor (friction 1.5)", fontsize=FS_S + .5)
    ax.set_xlabel("seconds")
    ax.set_ylabel("position (m)")
    ax.text(.62, .44, "tuned in one\nsimulator: hits", fontsize=FS_S, color=GREY)
    ax.text(.62, .16, "tuned in 30:\nstops", fontsize=FS_S, color=BLUE)
    ax = axs[1]
    ax.axvspan(1, 7, color="#F3F3F3", lw=0)
    for k, c, ls in (("one", GREY, "--"), ("many", BLUE, "-")):
        t = np.array(d[k]["grid_time"], dtype=float)
        cr = np.array(d[k]["grid_crash"])
        t[cr] = np.nan
        ax.plot(b[m], t[m], color=c, ls=ls, lw=1.6)
    ax.plot([.25, 2.2], [2.62, 2.62], color=GREY, lw=4, solid_capstyle="butt")
    ax.plot([.25, 1.1], [2.40, 2.40], color=BLUE, lw=4, solid_capstyle="butt")
    ax.text(2.3, 2.62, "crashes below 2.2", fontsize=FS_S, va="center", color=GREY)
    ax.text(1.2, 2.38, "crashes below 1.1", fontsize=FS_S, va="center", color=BLUE)
    ax.plot([4], [d["one"]["sim_time_at_exact"]], "o", color=RED, ms=5)
    ax.annotate("the one simulator", (4, .76), (3.6, .28), fontsize=FS_S, color=RED, arrowprops={"arrowstyle": "-", "color": RED, "lw": .7})
    ax.set_xlim(.25, 8)
    ax.set_ylim(0, 2.8)
    ax.set_title("time to stop at the goal (s)", fontsize=FS_S + .5)
    ax.set_xlabel("real friction (grey: the range of the 30)")
    for a in axs:
        clean(a)
    fig.tight_layout(pad=.3, w_pad=1)
    save(fig, "l49_dream.pdf", log)


def miles():
    rows = [("Phoenix", 102.126), ("San Francisco Bay Area", 99.105), ("Los Angeles", 82.461), ("Austin", 26.911), ("Atlanta", 12.013),
            ("six newer cities", 4.017 + 3.551 + 3.325 + 2.396 + 1.957 + 1.237)]
    check("sum of the cities", round(sum(r[1] for r in rows), 1), 339.1)
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=BLUE, height=.62)
    for yy, r in zip(y, rows):
        ax.text(r[1] + 2, yy, f"{r[1]:.1f}", va="center", fontsize=FS_S)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=FS_S)
    ax.set_xlim(0, 122)
    ax.set_xlabel("million miles without a driver")
    clean(ax)
    fig.tight_layout(pad=.3)
    save(fig, "l49_miles.pdf", log)


def stacks():
    fig, ax = canvas(5.5, 2.35)
    txt(ax, .05, 2.24, "Modular: a chain of parts, each with its own job", FS, bold=True, ha="left")
    xs = [.05, 1.17, 2.29, 3.41, 4.53]
    labs = ["sensors", "perception\nwhat is\naround me?", "prediction\nwhat will\nthey do?", "planning\nwhich path?", "control\nsteer, brake"]
    fcs = [T_BLUE, T_GREY, T_GREY, T_GREY, T_ORANGE]
    ecs = [BLUE, GREY, GREY, GREY, ORANGE]
    for i, (x, s) in enumerate(zip(xs, labs)):
        box(ax, x, 1.42, .92, .62, s, fc=fcs[i], ec=ecs[i])
        if i < 4:
            arrow(ax, (x + .93, 1.73), (x + 1.11, 1.73), INK)
    txt(ax, 2.75, 1.27, "between the parts: things a person can read (boxes, lanes, speeds)", FS_S, GREY)
    txt(ax, .05, .93, "End to end: one network, trained as a whole", FS, bold=True, ha="left")
    box(ax, .05, .22, .92, .55, "sensors", fc=T_BLUE, ec=BLUE)
    box(ax, 1.17, .22, 3.16, .55, "one neural network", fc=T_GREY, ec=GREY, fs=FS)
    box(ax, 4.53, .22, .92, .55, "path, or\nsteer, brake", fc=T_ORANGE, ec=ORANGE)
    arrow(ax, (.98, .495), (1.16, .495), INK)
    arrow(ax, (4.34, .495), (4.52, .495), INK)
    txt(ax, 2.75, .09, "inside: vectors nobody can read", FS_S, GREY)
    save(fig, "l49_stacks.pdf", log)


def rule3():
    n = np.logspace(1, 4, 200)                               # million miles
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.fill_between(n, 3 / (n / 100), .02, color=T_BLUE, lw=0)
    ax.plot(n, 3 / (n / 100), color=BLUE, lw=1.8)
    ax.axhline(1.09, color=INK, lw=1.1, ls="--")
    ax.text(10.8, 1.2, "human drivers: 1.09", fontsize=FS_S)
    ax.plot([275.2], [1.09], "o", color=RED, ms=5)
    ax.annotate("275 million\nmiles", (275, 1.09), (420, 2.4), fontsize=FS_S, color=RED, arrowprops={"arrowstyle": "-", "color": RED, "lw": .7})
    ax.text(70, 9, "3 / n", fontsize=FS + 1, color=BLUE)
    ax.text(28, .10, "still possible after\nn miles with 0 deaths", fontsize=FS_S, color=BLUE, ha="left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 10000)
    ax.set_ylim(.05, 40)
    ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
    ax.set_yticks([.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel("million miles without a fatality")
    ax.set_ylabel("deaths per 100 million miles")
    clean(ax)
    fig.tight_layout(pad=.3)
    save(fig, "l49_rule3.pdf", log)


def forest():
    r = load_json("l49_numbers.json")["rows"]
    rows = [("fatal crashes", "3, rough ruler", r["fatal"], INK), ("serious injury\nor worse", "4 crashes", r["serious"], BLUE),
            ("any injury", "215 crashes", r["injury"], BLUE)]
    fig, ax = plt.subplots(figsize=(5.5, 1.95))
    for y, (name, k, d, c) in zip((2, 1, 0), rows):
        rough = name == "fatal crashes"                      # national rate instead of the same cities: drawn dashed and hollow
        ax.plot([d["r_lo"], d["r_hi"]], [y, y], color=c, lw=1.6 if rough else 2.2, ls=(0, (3, 1.6)) if rough else "-", dash_capstyle="butt",
                solid_capstyle="butt")
        ax.plot([d["ratio"]], [y], "o", color=c, mfc="white" if rough else c, ms=6)
        ax.text(4.2, y, f"{d['ratio']:.2f}   ({d['r_lo']:.2f} to {d['r_hi']:.2f})", va="center", fontsize=FS_S + .5, color=c)
    ax.axvline(1, color=GREY, lw=1.2, ls="--")
    ax.text(1, 2.62, "same as human drivers", fontsize=FS_S, color=GREY, ha="center", va="bottom")
    ax.set_yticks([2, 1, 0], [f"{n}\n{k}" for n, k, _, _ in rows], fontsize=FS_S)
    ax.set_xscale("log")
    ax.set_xlim(.01, 3.6)
    ax.set_xticks([.01, .03, .1, .3, 1, 3], ["0.01", "0.03", "0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.set_ylim(-.5, 2.6)
    ax.set_xlabel("Waymo's rate divided by the human rate (log scale)")
    clean(ax)
    fig.subplots_adjust(left=.17, right=.72, bottom=.22, top=.88)
    save(fig, "l49_forest.pdf", log)


def cities():
    rows = [("Phoenix", -76), ("Los Angeles", -71), ("San Francisco", -35), ("Austin", 4), ("all four", -68)]
    fig, ax = plt.subplots(figsize=(2.75, 1.95))
    y = np.arange(5)[::-1].astype(float)
    y[-1] -= .25
    ax.barh(y, [r[1] for r in rows], color=[BLUE] * 3 + [RED] + [INK], height=.62)
    for yy, (n, v) in zip(y, rows):
        ax.text(v - 2 if v < 0 else v + 2, yy, f"{v:+d}%".replace("-", "\u2212"), va="center", ha="right" if v < 0 else "left", fontsize=FS_S)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=FS_S)
    ax.set_xlim(-98, 22)
    ax.set_xticks([])
    ax.set_xlabel("crash rate against human drivers")
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(pad=.3)
    save(fig, "l49_cities.pdf", log)


def humanoids():
    fig, ax = plt.subplots(figsize=(2.48, 1.85))
    rows = [("firm A", 19100), ("firm B", 22000)]
    ax.bar([0, 1], [r[1] for r in rows], .5, color=GREY)
    for i, r in enumerate(rows):
        ax.text(i, r[1] + 500, ("about " if i == 0 else "over ") + f"{r[1]:,}", ha="center", fontsize=FS_S)
    ax.set_xticks([0, 1], [r[0] for r in rows], fontsize=FS_S)
    ax.set_yticks([])
    ax.set_ylim(0, 25500)
    ax.set_title("humanoids shipped, first half of 2026", fontsize=FS_S + .5)
    clean(ax)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=.3)
    save(fig, "l49_humanoids.pdf", log)


def factory():
    rows = [("industrial\nrobots", 603307, BLUE), ("humanoids\n(estimate)", 18000, ORANGE)]
    check("robots per humanoid", round(rows[0][1] / rows[1][1]), 34)
    fig, ax = plt.subplots(figsize=(2.42, 2.2))
    for i, (n, v, c) in enumerate(rows):
        ax.bar([i], [v], .55, color=c)
        ax.text(i, v + 12000, f"{v:,}" if i == 0 else "about 18,000", ha="center", fontsize=FS)
    ax.set_xticks([0, 1], [r[0] for r in rows], fontsize=FS_S)
    ax.set_yticks([])
    ax.set_ylim(0, 670000)
    ax.set_title("new robots in 2025", fontsize=FS)
    clean(ax)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=.3)
    save(fig, "l49_factory.pdf", log)


def takes():
    n = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(3.2, 2.15))
    for p, c in ((.3, BLUE), (.1, GREY)):
        ax.plot(n, 100 * (1 - (1 - p) ** n), "o-", color=c, ms=2.6, lw=1.3)
    check("take 10, 30%", round(100 * (1 - .7 ** 10)), 97)
    check("take 10, 10%", round(100 * (1 - .9 ** 10)), 65)
    ax.plot([10, 10], [0, 97], color=RED, lw=.8, ls=":")
    ax.text(10.2, 102, "97%", fontsize=FS, color=BLUE, ha="center", va="bottom")
    ax.text(10.3, 55, "65%", fontsize=FS, color=GREY, ha="left", va="center")
    ax.text(4.8, 69, "works 30%\nof the time", fontsize=FS_S, color=BLUE, ha="left", va="center")
    ax.text(13, 50, "works 10%\nof the time", fontsize=FS_S, color=GREY, ha="left", va="center")
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("takes filmed")
    ax.set_ylabel("chance of one good take (%)")
    clean(ax)
    fig.tight_layout(pad=.3)
    save(fig, "l49_takes.pdf", log)


def decisions():
    rows = [("16 bits (14 GB)", 2.8), ("8 bits (7 GB)", 5.6), ("4 bits (3.5 GB)", 11.1)]
    fig, ax = plt.subplots(figsize=(2.75, 1.9))
    y = np.arange(3)[::-1]
    ax.barh(y, [r[1] for r in rows], color=ORANGE, height=.58)
    for yy, r in zip(y, rows):
        ax.text(r[1] + .25, yy, f"{r[1]:.1f}", va="center", fontsize=FS)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=FS_S)
    ax.set_xlim(0, 13.5)
    ax.set_xlabel("decisions per second, at most")
    clean(ax)
    fig.tight_layout(pad=.3)
    save(fig, "l49_decisions.pdf", log)


def block_map():
    fig, ax = canvas(5.5, 2.5)
    items = [("L49", "Physical AI", "what changes when\nthe output moves", T_ORANGE, ORANGE), ("L38", "Vision-language-action", "one network: camera and\nsentence to motor", T_ORANGE, ORANGE),
             ("L50", "World models to watch", "predict what happens\nnext, as pictures", T_RED, RED), ("L39", "JEPA: the objective", "predict a representation,\nnot the pixels", T_RED, RED),
             ("L40", "JEPA: planning", "choose actions with\nthe prediction", T_RED, RED), ("L51", "JEPA in 2026", "what is settled,\nwhat is not", T_GREY, GREY)]
    w, h = 1.62, .92
    pos = [(.05, 1.50), (1.94, 1.50), (3.83, 1.50), (.05, .20), (1.94, .20), (3.83, .20)]
    for (x, y), (n, t, d, fc, ec) in zip(pos, items):
        box(ax, x, y, w, h, "", fc=fc, ec=ec, lw=1.6 if n == "L49" else .8)
        txt(ax, x + w / 2, y + h - .15, n, FS, bold=True)
        txt(ax, x + w / 2, y + h - .35, t, FS_S, bold=True)
        txt(ax, x + w / 2, y + .24, d, FS_S)
    for a, b in ((0, 1), (1, 2), (3, 4), (4, 5)):
        arrow(ax, (pos[a][0] + w + .02, pos[a][1] + h / 2), (pos[b][0] - .02, pos[b][1] + h / 2), INK, 1.2)
    line(ax, [4.64, 4.64, .86], [1.48, 1.31, 1.31], INK, 1.2)
    arrow(ax, (.86, 1.31), (.86, 1.13), INK, 1.2)
    txt(ax, 1.80, .08, "+ practical: a tiny JEPA", FS_S, GREEN)
    txt(ax, 3.72, .08, "+ practical: a tiny world model", FS_S, GREEN)
    save(fig, "l49_map.pdf", log)


ALL = [landscape, machines, two_agents, metres, loop, sensors, open_closed, gain, pid, simreal, puck, dream, miles, stacks, rule3, forest,
       cities, factory, humanoids, takes, decisions, block_map]

if __name__ == "__main__":
    t0 = time.time()
    want = sys.argv[1:]
    unknown = set(want) - {f.__name__ for f in ALL}
    if unknown:
        raise SystemExit(f"unknown figures: {sorted(unknown)}")
    for f in ALL:
        if not want or f.__name__ in want:
            f()
    log.info(f"done in {time.time() - t0:.1f} s")
