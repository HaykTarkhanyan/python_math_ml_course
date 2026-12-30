"""All figures of L50 (world models you can watch), sections 0 to 3, and the arithmetic their slides print.

    ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l50_figs.py            # all, ~40 s on a busy laptop
    ./ma/.venv/Scripts/python.exe ml/ch21_physical_ai/py_src/l50_figs.py street     # one or more by name

Needs results/l50_toys.json (l50_toys.py). Numbers from papers and company pages are typed here with their source next to them.
Second half of the deck: l50_figs2.py.
"""
import sys
import time

import numpy as np

from l50_common import (BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, T_BLUE, T_GREEN, T_GREY, T_ORANGE, T_RED,
                        Rectangle, arrow, box, canvas, check, clean, load_json, plt, rect, save, setup_logging)

log = setup_logging("l50_figs")
W = 5.5


def pic(ax, arr, x, y, w, ec, lw=1.4, cmap="Greys", vmin=0, vmax=1):
    a = np.asarray(arr)
    if a.ndim == 1:
        a = a.reshape(int(round(len(a) ** 0.5)), -1)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.imshow(a, extent=(x, x + w, y, y + w), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest", zorder=2)
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec, lw=lw, zorder=3))


def street(ax, x, y, w, h, person, car, ec, crash=False):
    """A street from above. person: 0 = this kerb, 1 = the other kerb; car: 0 = left edge, 1 = right edge."""
    ax.add_patch(Rectangle((x, y), w, h, fc="#F6F6F6", ec=ec, lw=1.5))
    r0, r1 = y + 0.2 * h, y + 0.8 * h
    ax.add_patch(Rectangle((x, r0), w, r1 - r0, fc="#C9C9C9", ec="none"))
    for k in range(5):
        ax.add_patch(Rectangle((x + w * (0.60 + 0.052 * k), r0), w * 0.026, r1 - r0, fc="white", ec="none"))
    cx, cy = x + w * car, y + 0.52 * h
    ax.add_patch(Rectangle((cx - 0.1 * w, cy - 0.105 * h), 0.2 * w, 0.21 * h, fc=INK, ec="white", lw=0.5, zorder=4))
    px, py = x + 0.72 * w, y + h * (0.1 + 0.8 * person)
    ax.plot([px], [py], "o", ms=5, color=RED if crash else GREEN, mec="white", mew=0.5, zorder=5)
    if crash:
        ax.plot([px], [py], "x", ms=9, color=RED, mew=1.8, zorder=6)


# ---------------------------------------------------------------- cold open
def fig_street():
    v_car, v_walk, dist, width = 14.0, 1.4, 42.0, 7.0
    check("car arrives, s", dist / v_car, 3.0, 1e-9)
    check("50 km/h in m/s", 50 / 3.6, 14, 0.12)
    check("crossing, s", width / v_walk, 5.0, 1e-9)
    check("walked in 3 s, m", v_walk * 3, 4.2, 1e-9)
    fig, ax = canvas(W, 2.42)
    w, h = 1.02, 0.84
    street(ax, 0.05, 0.78, w, h, 0.02, 0.1, BLUE)
    ax.text(0.05 + w / 2, 1.74, "now (real)", ha="center", fontsize=FS_S, color=BLUE, fontweight="bold")
    ax.text(0.05 + w / 2, 0.57, "a car 42 m away,\n14 metres per second", ha="center", va="center", fontsize=FS_S)
    rows = [(1.32, "walk", [(0.275, 0.307), (0.425, 0.513), (0.575, 0.72)]), (0.1, "wait", [(0.02, 0.307), (0.02, 0.513), (0.02, 0.72)])]
    for y, name, frames in rows:
        box(ax, 1.36, y + 0.24, 0.55, 0.32, name, fc=T_ORANGE, ec=ORANGE, fs=FS, bold=True)
        arrow(ax, (1.1, 1.2), (1.34, y + 0.4), ORANGE, 1.1)
        for i, (p, c) in enumerate(frames):
            x = 2.12 + i * 1.13
            street(ax, x, y, w, h, p, c, RED, crash=(name == "walk" and i == 2))
            if y > 1:
                ax.text(x + w / 2, y + h + 0.07, f"in {i + 1} s", ha="center", fontsize=FS_S, color=RED)
        arrow(ax, (1.92, y + 0.4), (2.1, y + 0.4), RED, 1.1)
    ax.text(2.12 + 1.64, 1.1, "imagined, one film per action", ha="center", fontsize=FS_S, color=RED, fontweight="bold")
    save(fig, "l50_street.pdf", log)


def fig_two_kinds():
    fig, ax = canvas(W, 2.1)
    street(ax, 0.05, 0.86, 0.95, 0.78, 0.02, 0.1, BLUE)
    ax.text(0.52, 1.72, "the picture now", ha="center", fontsize=FS_S, color=BLUE)
    box(ax, 0.2, 0.3, 0.65, 0.3, "walk", fc=T_ORANGE, ec=ORANGE, fs=FS, bold=True)
    for y, name, sub in ((1.12, "watchable", "draws the next picture"), (0.12, "latent", "predicts the next numbers")):
        box(ax, 1.55, y + 0.1, 1.15, 0.62, "", fc=T_GREY, ec=GREY)
        ax.text(2.125, y + 0.5, name, ha="center", va="center", fontsize=FS + 1, fontweight="bold")
        ax.text(2.125, y + 0.28, "world model", ha="center", va="center", fontsize=FS_S)
        arrow(ax, (1.04, 1.2), (1.53, y + 0.45), BLUE, 1.0)
        arrow(ax, (0.87, 0.45), (1.53, y + 0.35), ORANGE, 1.0)
        arrow(ax, (2.72, y + 0.41), (3.0, y + 0.41), RED, 1.1)
    street(ax, 3.05, 1.12, 0.98, 0.8, 0.24, 0.32, RED)
    for i, v in enumerate(("0.7", "-1.2", "0.1", "0.9")):
        rect(ax, 3.05 + i * 0.33, 0.4, 0.33, 0.27, T_RED, RED, 0.8)
        ax.text(3.215 + i * 0.33, 0.535, v, ha="center", va="center", fontsize=FS_S)
    ax.text(4.5, 0.535, "...", ha="center", va="center", fontsize=FS)
    ax.text(4.15, 1.62, "you can look at it", ha="left", va="center", fontsize=FS_S)
    ax.text(4.15, 1.4, "today", ha="left", va="center", fontsize=FS, fontweight="bold")
    ax.text(3.05, 0.2, "nothing to look at: from L39 on", ha="left", va="center", fontsize=FS_S)
    save(fig, "l50_two_kinds.pdf", log)


# ---------------------------------------------------------------- 1. the room
CELL = 0.86
ROOM = {"start": (0, 1), "ice": (1, 1), "goal": (2, 1), "A": (0, 0), "B": (1, 0), "C": (2, 0)}


def room(ax, x0, y0, cell=CELL):
    for name, (c, r) in ROOM.items():
        fc = {"ice": "#DDF3FA", "goal": T_GREEN, "start": T_BLUE}.get(name, "#F3EADF")
        rect(ax, x0 + c * cell, y0 + r * cell, cell, cell, fc, GREY, 0.8)
        ax.text(x0 + (c + 0.06) * cell, y0 + (r + 0.11) * cell, name if len(name) > 1 else f"carpet {name}", fontsize=FS_S, va="center",
                color={"goal": GREEN, "start": BLUE}.get(name, INK), fontweight="bold" if name in ("goal", "start") else "normal")


def centre(x0, y0, name, cell=CELL):
    c, r = ROOM[name]
    return x0 + (c + 0.5) * cell, y0 + (r + 0.42) * cell


def robot(ax, x, y, color=BLUE):
    box(ax, x - 0.13, y - 0.11, 0.26, 0.2, "", fc=color, ec=color, r=0.03)
    ax.plot([x - 0.05, x + 0.05], [y, y], "o", ms=2.2, color="white", zorder=6)


def fig_room():
    fig, ax = canvas(2.75, 1.95)
    x0, y0 = 0.08, 0.1
    room(ax, x0, y0)
    robot(ax, *centre(x0, y0, "start"))
    gx, gy = centre(x0, y0, "goal")
    ax.plot([gx], [gy], marker="*", ms=13, color=GREEN)
    s, a = centre(x0, y0, "start"), centre(x0, y0, "A")
    arrow(ax, (s[0] + 0.18, s[1]), (s[0] + 0.62, s[1]), ORANGE, 1.8)
    ax.text(s[0] + 0.41, s[1] - 0.15, "right", fontsize=FS_S, color="#9A6A00", ha="center")
    arrow(ax, (s[0], s[1] - 0.16), (s[0], a[1] + 0.12), ORANGE, 1.8)
    ax.text(s[0] + 0.07, a[1] + 0.27, "down", fontsize=FS_S, color="#9A6A00", ha="left")
    save(fig, "l50_room.pdf", log)


def fig_routes():
    ice, carpet = 1.0 * 18 / 30, (49 / 50) ** 4
    check("ice route", ice, 0.60, 1e-9)
    check("carpet route", carpet, 0.922, 5e-4)
    check("jump", 1 / 1, 1.0)
    p2 = lambda k, n: (k + 2) / (n + 4)
    check("jump, +2/+4", p2(1, 1), 0.60, 1e-9)
    check("ice step, +2/+4", p2(18, 30), 0.588, 5e-4)
    check("ice first step, +2/+4", p2(20, 20), 0.917, 5e-4)
    check("ice route, +2/+4", p2(20, 20) * p2(18, 30), 0.539, 5e-4)
    check("carpet step, +2/+4", p2(49, 50), 0.944, 5e-4)
    check("carpet route, +2/+4", p2(49, 50) ** 4, 0.80, 0.005)
    z = 1.959964
    lo = (1 + z * z / 2) / (1 + z * z) - z / (1 + z * z) * (z * z / 4) ** 0.5
    check("Wilson low end of 1 of 1", lo, 0.21, 0.005)
    for name, jump in (("l50_routes.pdf", False), ("l50_jump.pdf", True)):
        fig, ax = canvas(2.75, 2.1)
        x0, y0 = 0.08, 0.1
        room(ax, x0, y0)
        pts = {k: centre(x0, y0, k) for k in ROOM}
        robot(ax, *pts["start"], BLUE)
        ax.plot([pts["goal"][0]], [pts["goal"][1]], marker="*", ms=13, color=GREEN)
        s, i, g, a, b, c = (pts[k] for k in ("start", "ice", "goal", "A", "B", "C"))
        def seg(p, q, t, dx=0, dy=0.1, color=RED):
            arrow(ax, p, q, color, 1.6)
            ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, t, ha="center", va="center", fontsize=FS_S, color=color)
        seg((s[0] + 0.17, s[1]), (i[0] - 0.05, i[1]), "1.00")
        seg((i[0] + 0.02, i[1]), (g[0] - 0.14, g[1]), "0.60")
        seg((s[0], s[1] - 0.15), (a[0], a[1] + 0.06), "0.98", 0.18, 0.02)
        seg((a[0] + 0.03, a[1]), (b[0] - 0.05, b[1]), "0.98", 0, -0.1)
        seg((b[0] + 0.02, b[1]), (c[0] - 0.05, c[1]), "0.98", 0, -0.1)
        seg((c[0], c[1] + 0.03), (g[0], g[1] - 0.15), "0.98", 0.18, 0.0)
        if jump:
            arrow(ax, (s[0] + 0.05, s[1] + 0.14), (g[0] - 0.05, g[1] + 0.14), ORANGE, 2.0, rad=-0.38)
            ax.text(i[0], 2.0, "jump: 1.00", ha="center", va="center", fontsize=FS, color="#9A6A00", fontweight="bold")
        save(fig, name, log)


def fig_luck():
    d = load_json("l50_toys.json")["luck"]
    ns, pr = d["tries_each"], d["promise_of_best"]
    check("best of 20, one try", round(pr[0], 2), 1.00)
    check("best of 20, ten tries", round(pr[2], 2), 0.79)
    check("best of 20, hundred tries", round(pr[4], 2), 0.59)
    fig, ax = plt.subplots(figsize=(3.3, 2.25))
    fig.subplots_adjust(0.14, 0.18, 0.97, 0.93)
    ax.plot(ns, pr, "o-", color=RED, lw=1.8, ms=4)
    ax.axhline(0.5, color=BLUE, lw=1.8)
    for n, p in zip(ns, pr):
        ax.text(n * (1.12 if n == 1 else 1), p + 0.035, f"{100 * p:.0f}%", ha="center", fontsize=FS_S, color=RED)
    ax.text(1, 0.445, "what the robot really gets: 50%", color=BLUE, fontsize=FS_S)
    ax.text(5.2, 0.925, "what the model promises", color=RED, fontsize=FS_S)
    ax.set_xscale("log")
    ax.set_xlim(0.62, 480)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_ylim(0.38, 1.1)
    ax.set_yticks([0.5, 0.75, 1.0], ["50%", "75%", "100%"])
    ax.set_xlabel("times each action was tried in the log")
    clean(ax)
    save(fig, "l50_luck.pdf", log)


# ---------------------------------------------------------------- 2. inside the dream
def fig_squeeze():
    d = load_json("l50_toys.json")["squeeze"]
    log.info(f"squeeze: explained by PCA {d['explained_pca']:.3f}, by the network {d['explained_net']:.3f}")
    fig, ax = canvas(W, 2.25)
    s = 0.62
    ax.text(0.03, 1.1, "16 x 16 =\n256 numbers\nin", fontsize=FS_S, va="center")
    check("numbers in a toy picture", d["numbers_in"], 256)
    for i in range(3):
        y = 1.42 - i * 0.68
        pic(ax, d["original"][i], 0.98, y, s, BLUE)
        a, b = d["code"][i]
        ax.text(2.21, y + s / 2, f"{a:.1f}, {b:.1f}", ha="center", va="center", fontsize=FS_S)
        arrow(ax, (0.98 + s + 0.04, y + s / 2), (1.87, y + s / 2), GREY, 0.9)
        arrow(ax, (2.6, y + s / 2), (2.94, y + s / 2), GREY, 0.9)
        pic(ax, np.clip(d["pca"][i], 0, 1), 3.0, y, s, RED)
        pic(ax, d["net"][i], 4.2, y, s, RED)
    for t, x, c in (("real picture", 1.29, BLUE), ("2 numbers", 2.21, INK), ("PCA rebuilds it", 3.31, RED), ("a network rebuilds it", 4.51, RED)):
        ax.text(x, 2.14, t, ha="center", va="center", fontsize=FS_S, color=c, fontweight="bold")
    save(fig, "l50_squeeze.pdf", log)


def fig_vmc():
    check("CarRacing weights", 4_348_547 + 422_368 + 867, 4_771_782)                       # Ha & Schmidhuber 2018, section 3.2
    check("controller share, %", 100 * 867 / 4_771_782, 0.018, 5e-4)
    check("controller = (32 + 256) x 3 + 3", (32 + 256) * 3 + 3, 867)                         # z 32, h 256 (appendix), 3 actions
    check("picture numbers 64x64x3", 64 * 64 * 3, 12_288)
    check("12288 / 32", 12_288 / 32, 384.0)
    fig, ax = canvas(W, 1.92)
    street(ax, 0.05, 1.0, 0.85, 0.7, 0.02, 0.15, BLUE)
    ax.text(0.47, 1.79, "picture: 12,288", ha="center", fontsize=FS_S, color=BLUE)
    specs = [(1.2, "V", "eyes", "squeeze the picture", "4,348,547 weights", T_BLUE, BLUE),
             (2.72, "M", "memory", "predict the next code", "422,368 weights", T_RED, RED),
             (4.24, "C", "controller", "choose the action", "867 weights", T_ORANGE, ORANGE)]
    for x, letter, name, what, n, fc, ec in specs:
        box(ax, x, 0.88, 1.2, 0.94, "", fc=fc, ec=ec, lw=1.0)
        ax.text(x + 0.6, 1.6, f"{letter}: {name}", ha="center", va="center", fontsize=FS + 1, fontweight="bold")
        ax.text(x + 0.6, 1.33, what, ha="center", va="center", fontsize=FS_S)
        ax.text(x + 0.6, 1.08, n, ha="center", va="center", fontsize=FS_S, color=INK)
    arrow(ax, (0.92, 1.35), (1.18, 1.35), BLUE, 1.1)
    arrow(ax, (2.42, 1.35), (2.7, 1.35), GREY, 1.1)
    arrow(ax, (3.94, 1.35), (4.22, 1.35), GREY, 1.1)
    ax.text(2.56, 0.72, "code: 32 numbers", ha="center", fontsize=FS_S)
    ax.text(4.08, 0.72, "code + memory", ha="center", fontsize=FS_S)
    ax.plot([4.84, 4.84, 3.32], [0.86, 0.36, 0.36], color=ORANGE, lw=1.2)
    arrow(ax, (3.32, 0.36), (3.32, 0.86), ORANGE, 1.2)
    ax.text(4.08, 0.42, "action", ha="center", fontsize=FS_S, color="#9A6A00")
    arrow(ax, (4.84, 0.36), (4.84, 0.08), ORANGE, 1.2)
    ax.text(4.75, 0.17, "to the game", ha="right", fontsize=FS_S, color="#9A6A00")
    save(fig, "l50_vmc.pdf", log)


def fig_carracing():
    rows = [("DQN (2017)", 343, 18, LIGHT), ("A3C, continuous (2017)", 591, 45, LIGHT), ("only V", 632, 251, T_BLUE),
            ("A3C, discrete (2016)", 652, 10, LIGHT), ("best on the leaderboard", 838, 11, LIGHT), ("V and M", 906, 21, RED)]   # Table 1
    fig, ax = plt.subplots(figsize=(4.9, 2.0))
    fig.subplots_adjust(0.31, 0.21, 0.95, 0.98)
    for i, (n, v, sd, c) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.66, ec=GREY, lw=0.4)
        ax.text(12, i, f"{v} ± {sd}", va="center", fontsize=FS_S, color="white" if c == RED else INK)
    ax.set_yticks(range(6), [r[0] for r in rows])
    ax.axvline(900, color=GREEN, lw=1.3, ls="--")
    ax.text(893, 0.0, "solved: 900", color=GREEN, fontsize=FS_S, ha="right", va="center")
    ax.set_xlim(0, 980)
    ax.set_xlabel("average score over 100 tracks")
    clean(ax)
    save(fig, "l50_carracing.pdf", log)


DOOM = [("0.10", 2086, 140, 193, 58), ("0.50", 2060, 277, 196, 50), ("1.00", 1145, 690, 868, 511),
        ("1.15", 918, 546, 1092, 556), ("1.30", 732, 269, 753, 139)]                                        # Table 2


def fig_doom():
    check("standard error of the 1092", 556 / 100 ** 0.5, 55.6, 1e-9)
    check("dream seconds", 2086 / 2100 * 60, 59.6, 0.05)
    check("real seconds", 193 / 2100 * 60, 5.5, 0.05)
    fig, ax = plt.subplots(figsize=(5.2, 2.2))
    fig.subplots_adjust(0.10, 0.18, 0.99, 0.96)
    x = np.arange(5)
    ax.bar(x - 0.19, [d[1] for d in DOOM], 0.36, color=RED)
    ax.bar(x + 0.19, [d[3] for d in DOOM], 0.36, color=BLUE)
    for i, d in enumerate(DOOM):
        ax.text(i - 0.19, d[1] + 30, str(d[1]), ha="center", fontsize=FS_S, color=RED, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=0.4))
        ax.text(i + 0.19, d[3] + 30, str(d[3]), ha="center", fontsize=FS_S, color=BLUE, fontweight="bold")
    ax.axhline(750, color=GREEN, lw=1.0, ls="--", zorder=0)
    ax.text(4.48, 750, "solved: 750", color=GREEN, fontsize=FS_S, va="bottom")
    ax.axhline(210, color=GREY, lw=1.0, ls=":", zorder=0)
    ax.text(4.48, 210, "random: 210", color=GREY, fontsize=FS_S, va="bottom")
    ax.text(1.62, 2050, "score in the dream", color=RED, fontsize=FS, fontweight="bold")
    ax.text(1.62, 1830, "the same controller in the real game", color=BLUE, fontsize=FS, fontweight="bold")
    ax.set_xticks(x, [d[0] for d in DOOM])
    ax.set_xlabel("temperature of the dream while the controller was trained")
    ax.set_ylim(0, 2350)
    ax.set_xlim(-0.5, 5.2)
    ax.set_yticks([0, 1000, 2000])
    clean(ax)
    save(fig, "l50_doom.pdf", log)


def fig_dreamers():
    check("100M steps at 20 per second, days", 100e6 / 20 / 86400, 57.9, 0.05)
    fig, ax = canvas(W, 2.0)
    ax.set_ylim(0.23, 2.23)
    # left: DreamerV3 loop
    ax.text(1.3, 2.13, "DreamerV3 (2023): plays and dreams", ha="center", fontsize=FS, fontweight="bold")
    b = [(0.05, 1.3, "the real game", T_BLUE, BLUE), (1.6, 1.3, "world model", T_GREY, GREY),
         (1.6, 0.3, "practice in\ndreams, 16 steps", T_RED, RED), (0.05, 0.3, "controller", T_ORANGE, ORANGE)]
    for x, y, t, fc, ec in b:
        box(ax, x, y, 1.02, 0.52, t, fc=fc, ec=ec, lw=1.0)
    arrow(ax, (1.09, 1.56), (1.58, 1.56), BLUE, 1.2)
    ax.text(1.335, 1.65, "steps", ha="center", fontsize=FS_S, color=BLUE)
    arrow(ax, (2.11, 1.28), (2.11, 0.84), GREY, 1.2)
    arrow(ax, (1.58, 0.56), (1.09, 0.56), RED, 1.2)
    arrow(ax, (0.56, 0.84), (0.56, 1.28), ORANGE, 1.2)
    ax.text(0.62, 1.06, "plays on", fontsize=FS_S, color="#9A6A00", va="center")
    ax.plot([2.82, 2.82], [0.28, 2.1], color=LIGHT, lw=0.8)
    # right: Dreamer 4
    ax.text(4.2, 2.13, "Dreamer 4 (2025): only dreams", ha="center", fontsize=FS, fontweight="bold")
    b = [(2.95, 1.3, "recordings of\nother players", T_BLUE, BLUE), (4.45, 1.3, "world model", T_GREY, GREY),
         (4.45, 0.3, "practice in\ndreams", T_RED, RED), (2.95, 0.3, "controller", T_ORANGE, ORANGE)]
    for x, y, t, fc, ec in b:
        box(ax, x, y, 1.0, 0.52, t, fc=fc, ec=ec, lw=1.0)
    arrow(ax, (3.97, 1.56), (4.43, 1.56), BLUE, 1.2)
    arrow(ax, (4.95, 1.28), (4.95, 0.84), GREY, 1.2)
    arrow(ax, (4.43, 0.56), (3.97, 0.56), RED, 1.2)
    ax.text(3.45, 1.06, "no way back: the real\ngame is only the exam", fontsize=FS_S, color=GREY, ha="center", va="center")
    save(fig, "l50_dreamers.pdf", log)


def wilson(k, n, z=1.959964):
    p = k / n
    m, h = (k + z * z / 2) / (n + z * z), z / (n + z * z) * (n * p * (1 - p) + z * z / 4) ** 0.5
    return m - h, m + h


def fig_diamonds():
    items = ["wooden pickaxe", "stone pickaxe", "iron pickaxe", "diamond"]
    vpt, vla, clone, d4 = [0.0, 0.0, 0.0, 0.0], [94.1, 76.7, 11.2, 0.0], [97.3, 89.4, 16.9, 0.0], [96.6, 90.1, 29.0, 0.7]   # Table 7
    check("diamonds in 1000 episodes", round(1000 * 0.007), 7)
    lo, hi = wilson(7, 1000)
    check("Wilson low", 100 * lo, 0.3, 0.05)
    check("Wilson high", 100 * hi, 1.4, 0.05)
    check("iron pickaxe gain", 29.0 / 16.9, 1.7, 0.02)
    fig, ax = plt.subplots(figsize=(5.2, 2.05))
    fig.subplots_adjust(0.08, 0.12, 0.99, 0.97)
    x = np.arange(4)
    for off, vals, c, n in ((-0.27, vla, LIGHT, "copies players, from a vision-language model"),
                            (0, clone, T_RED, "copies players, from the world model"), (0.27, d4, RED, "+ practice in dreams: Dreamer 4")):
        ax.bar(x + off, vals, 0.26, color=c, label=n)
        for i, v in enumerate(vals):
            ax.text(i + off, v + 2, f"{v:g}", ha="center", fontsize=FS_S, fontweight="bold" if c == RED else "normal")
    ax.set_xticks(x, items)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.legend(fontsize=FS_S, frameon=False, loc="upper right", bbox_to_anchor=(1.01, 0.98), handlelength=1.2)
    clean(ax)
    save(fig, "l50_diamonds.pdf", log)


DOJO = [("peg into\na hole", 43.3, 81.7), ("tube into\na rack", 51.7, 73.3), ("bun onto a\nyellow cup", 63.3, 76.7), ("bun onto a\nwhite cup", 11.7, 55.0)]


def fig_dojo():
    before, after = [round(b * 0.6) for _, b, _ in DOJO], [round(a * 0.6) for _, _, a in DOJO]          # 60 trials per policy and task
    for (n, b, a), kb, ka in zip(DOJO, before, after):
        check(f"{n!r} before", 100 * kb / 60, b, 0.06)
        check(f"{n!r} after", 100 * ka / 60, a, 0.06)
    check("before, of 240", (sum(before), round(100 * sum(before) / 240, 1)), (102, 42.5))
    check("after, of 240", (sum(after), round(100 * sum(after) / 240, 1)), (172, 71.7))
    fig, ax = plt.subplots(figsize=(4.6, 1.95))
    fig.subplots_adjust(0.09, 0.2, 0.99, 0.97)
    x = np.arange(4)
    ax.bar(x - 0.19, [d[1] for d in DOJO], 0.36, color=T_BLUE, ec=BLUE, lw=0.6, label="before")
    ax.bar(x + 0.19, [d[2] for d in DOJO], 0.36, color=BLUE, label="after practice in the world model")
    for i, (kb, ka) in enumerate(zip(before, after)):
        ax.text(i - 0.19, DOJO[i][1] + 2, f"{DOJO[i][1]:.0f}%\n({kb})", ha="center", va="bottom", fontsize=FS_S, linespacing=1.05)
        ax.text(i + 0.19, DOJO[i][2] + 2, f"{DOJO[i][2]:.0f}%\n({ka})", ha="center", va="bottom", fontsize=FS_S, fontweight="bold", color=BLUE,
                linespacing=1.05)
    ax.set_xticks(x, [d[0] for d in DOJO])
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.set_ylim(0, 132)
    ax.legend(fontsize=FS_S, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.01, 1.06))
    clean(ax)
    save(fig, "l50_dojo.pdf", log)


# ---------------------------------------------------------------- 3. video models
def fig_blur():
    d = load_json("l50_toys.json")["denoise"]
    fig, ax = canvas(W, 1.75)
    s = 0.72
    for i, p in enumerate(d["past"]):
        pic(ax, p, 0.05 + i * 0.8, 0.52, s, BLUE)
    ax.text(1.2, 1.34, "the past: three pictures", ha="center", fontsize=FS_S, color=BLUE, fontweight="bold")
    arrow(ax, (2.47, 0.95), (2.72, 1.12), GREY, 1.0)
    arrow(ax, (2.47, 0.8), (2.72, 0.62), GREY, 1.0)
    pic(ax, d["real_left"], 2.78, 0.93, s, BLUE)
    pic(ax, d["real_right"], 2.78, 0.1, s, BLUE)
    ax.text(3.56, 1.29, "half of the\ntime: left", fontsize=FS_S, va="center", color=BLUE)
    ax.text(3.56, 0.46, "half of the\ntime: right", fontsize=FS_S, va="center", color=BLUE)
    pic(ax, d["average"], 4.6, 0.52, s, RED)
    ax.text(4.96, 1.42, "smallest squared\nerror: the average", ha="center", va="center", fontsize=FS_S, color=RED, fontweight="bold")
    ax.text(4.96, 0.35, "two half balls:\nthis never happens", ha="center", va="center", fontsize=FS_S)
    save(fig, "l50_blur.pdf", log)


def fig_denoise():
    d = load_json("l50_toys.json")["denoise"]
    fig, ax = canvas(W, 2.3)
    s, idx = 0.7, [0, 3, 4, 5, 6, 8]
    ax.text(0.03, 1.42 + s / 2, "the\npicture", fontsize=FS_S, va="center")
    ax.text(0.03, 0.3 + s / 2, "guess of\nthe clean\npicture", fontsize=FS_S, va="center", color=RED)
    for j, i in enumerate(idx):
        x = 0.72 + j * 0.8
        z = np.array(d["run_left"]["noisy"][i])
        pic(ax, z, x, 1.42, s, GREY if i < 8 else RED, vmin=-0.6 * (1 - i / 8), vmax=1 + 0.6 * (1 - i / 8))
        ax.text(x + s / 2, 2.2, {0: "t = 0, noise", 8: "t = 1, done"}.get(i, f"t = {i / 8:.3g}"), ha="center", va="center", fontsize=FS_S)
        if i < 8:
            pic(ax, d["run_left"]["guess"][i], x, 0.3, s, RED)
            arrow(ax, (x + s * 0.5, 1.39), (x + s * 0.5, 1.03), GREY, 0.9)
            if j < len(idx) - 1:
                arrow(ax, (x + s * 0.88, 1.03), (x + 0.8 + s * 0.12, 1.39), RED, 0.9)
    ax.text(0.72 + s / 2, 0.15, "the average", ha="center", va="center", fontsize=FS_S, color=RED)
    ax.text(0.72 + 4 * 0.8 + s / 2, 0.15, "one future", ha="center", va="center", fontsize=FS_S, color=RED)
    save(fig, "l50_denoise.pdf", log)


def fig_starts():
    d = load_json("l50_toys.json")["denoise"]
    check("share that ends left", d["share_left"], 0.471, 1e-9)
    check("distance to a real future, one go", d["distance_one_go"], 0.096, 5e-4)
    check("distance to a real future, 8 steps", d["distance_steps"], 0.002, 5e-5)
    # by hand: one number
    for sgn, key in ((1, "0.4"), (-1, "-0.4")):
        rows = d["by_hand"][key]
        want = [(0, 0.40, 0.00, -0.40, 0.30), (0.25, 0.30, 0.13, -0.22, 0.24), (0.5, 0.24, 0.45, 0.42, 0.35), (0.75, 0.35, 1.00, 2.60, 1.00)]  # L38
        for r, w in zip(rows, want):
            check("by-hand denoising, t", r[0], w[0], 1e-9)
            for a, b in zip(r[1:], w[1:]):
                check("by-hand denoising", a, sgn * b, 0.0051)
    for t, share in ((0, 1 / 4), (0.25, 1 / 3), (0.5, 1 / 2), (0.75, 1)):
        check("0.25 x direction as a share of the way", 0.25 / (1 - t), share, 1e-12)
    fig, ax = canvas(W, 1.0)
    s = 0.62
    for i in range(8):
        pic(ax, d["eight_ends"][i], 0.05 + i * 0.68, 0.1, s, RED)
        ax.text(0.05 + i * 0.68 + s / 2, 0.85, f"noise {i + 1}", ha="center", va="center", fontsize=FS_S)
    save(fig, "l50_starts.pdf", log)


def fig_pixels():
    """Four pixels of the picture run: the same recipe, every pixel at once, and the pixels decide together."""
    d = load_json("l50_toys.json")["denoise"]
    g = np.array(d["run_left"]["guess"]).reshape(-1, 24, 24)
    end = np.array(d["run_left"]["noisy"][-1]).reshape(24, 24)
    px = {"A": (14, 4), "B": (14, 18), "C": (22, 12), "D": (3, 12)}                       # row, column
    check("pixels", 24 * 24, 576)
    t = np.arange(9) / 8
    curve = {k: np.append(g[:, r, c], end[r, c]) for k, (r, c) in px.items()}
    log.info("pixels: " + "; ".join(f"{k} {np.round(v, 2).tolist()}" for k, v in curve.items()))
    fig, ax = canvas(3.0, 1.8)
    s = 0.69
    for y, img, name in ((0.95, g[0], "first guess"), (0.04, end, "at the end")):
        pic(ax, img, 0.05, y, s, RED)
        ax.text(0.05 + s / 2, y + s + 0.075, name, ha="center", va="center", fontsize=FS_S)
        for k, (r, c) in px.items():
            up = 5.2 if k in "AB" else 0                                                  # above the ball, or the ball hides the letter
            ax.text(0.05 + (c + 0.5) / 24 * s, y + (23.5 - r + up) / 24 * s, k, ha="center", va="center", fontsize=FS_S, fontweight="bold",
                    color=RED if k in "AB" else "white" if k == "C" else GREY, zorder=6)
    b = fig.add_axes([0.37, 0.20, 0.61, 0.69])
    for k, col, ls in (("A", RED, "-"), ("B", RED, "--"), ("C", GREY, "-"), ("D", GREY, "--")):
        b.plot(t, curve[k], ls=ls, color=col, lw=1.6, marker="o", ms=2.5)
    b.text(0.56, 0.86 * curve["A"].max(), "A", color=RED, fontsize=FS, fontweight="bold")
    b.text(0.56, 0.12, "B", color=RED, fontsize=FS, fontweight="bold")
    b.text(0.93, curve["C"][-1] + 0.05, "C", color=GREY, fontsize=FS, fontweight="bold")
    b.text(0.93, 0.05, "D", color=GREY, fontsize=FS, fontweight="bold")
    b.set_xlim(-0.03, 1.05)
    b.set_ylim(-0.05, 1.12)
    b.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    b.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    b.set_xlabel("t", labelpad=1)
    b.set_title("the guess for four pixels", fontsize=FS_S, pad=3)
    clean(b)
    save(fig, "l50_pixels.pdf", log)


def fig_loop():
    d = load_json("l50_toys.json")["denoise"]
    fig, ax = canvas(W, 2.0)
    s = 0.6
    for i, p in enumerate(d["past"]):
        pic(ax, p, 0.08 + i * 0.66, 1.1, s, BLUE)
    ax.text(1.05, 1.83, "the last pictures", ha="center", va="center", fontsize=FS_S, color=BLUE, fontweight="bold")
    box(ax, 0.98, 0.62, 0.84, 0.3, "action", fc=T_ORANGE, ec=ORANGE, fs=FS, bold=True)
    pic(ax, d["run_left"]["noisy"][0], 0.08, 0.3, s, GREY, vmin=-2, vmax=2)
    ax.text(0.38, 0.17, "fresh noise", ha="center", va="center", fontsize=FS_S)
    box(ax, 2.6, 0.78, 1.25, 0.92, "", fc=T_GREY, ec=GREY)
    ax.text(3.22, 1.4, "video model", ha="center", va="center", fontsize=FS + 1, fontweight="bold")
    ax.text(3.22, 1.1, "clean the noise,\nstep by step", ha="center", va="center", fontsize=FS_S)
    arrow(ax, (2.05, 1.4), (2.58, 1.4), BLUE, 1.1)
    arrow(ax, (1.84, 0.8), (2.58, 1.1), ORANGE, 1.1)
    arrow(ax, (0.72, 0.45), (2.58, 0.86), GREY, 1.0, rad=0.12)
    arrow(ax, (3.87, 1.24), (4.35, 1.24), RED, 1.2)
    pic(ax, d["run_left"]["noisy"][-1], 4.4, 0.94, s, RED)
    ax.text(4.7, 1.67, "next picture", ha="center", va="center", fontsize=FS_S, color=RED, fontweight="bold")
    ax.plot([4.7, 4.7, 2.3], [0.9, 0.16, 0.16], color=RED, lw=1.2)
    arrow(ax, (2.3, 0.16), (2.3, 1.36), RED, 1.2)
    ax.text(3.5, 0.29, "it becomes part of the past", ha="center", va="center", fontsize=FS_S, color=RED)
    save(fig, "l50_loop.pdf", log)


MARKS, SHADES = ["v", "^", "s", "D", "o"], ["#7A4B00", "#B87700", "#D99400", "#F2A800", "#A08050"]      # all actions: shades of orange


def fig_buttons():
    d = load_json("l50_toys.json")["buttons"]
    check("codes agree with hidden keys", d["agreement"], 0.9665, 1e-9)
    check("named with 5, 10, 20, 50 labels", [round(100 * a) for a in d["accuracy_after_naming"]], [63, 84, 94, 97])
    pts, codes = np.array(d["points"]), np.array(d["codes"])
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    fig.subplots_adjust(0.15, 0.17, 0.98, 0.98)
    off = {0: (1.35, -0.75), 1: (1.5, 0.0), 2: (0, 1.15), 3: (0, 1.15), 4: (0, 1.2)}
    for c, (x, y) in enumerate(d["centres"]):
        ax.scatter(*pts[codes == c].T, s=7, marker=MARKS[c], color=SHADES[c], alpha=0.7, lw=0)
        ax.text(x + off[c][0], y + off[c][1], f"button {c + 1}", ha="center", va="center", fontsize=FS_S, color="#7A4B00", fontweight="bold")
    ax.set_xlabel("change to the right")
    ax.set_ylabel("change upwards")
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-2.3, 4.2)
    clean(ax)
    save(fig, "l50_buttons.pdf", log)


def fig_genie():
    check("numbers in a Genie 1 frame", 160 * 90 * 3, 43_200)
    check("bits for 1 of 8", np.log2(8), 3.0)
    check("Genie memory, s", 16 / 10, 1.6)
    check("Genie clips, hours", 6.8e6 * 16 / 3600, 30_222, 1)
    check("pairs of neighbouring pictures, billions", 30_000 * 3600 * 10 / 1e9, 1.08, 1e-9)
    check("pairs per code, millions", 30_000 * 3600 * 10 / 8 / 1e6, 135, 1e-9)
    fig, ax = canvas(W, 2.22)
    ax.set_ylim(0.08, 2.30)

    def two(x, y, px, ec):
        """A tiny platform game: the player is at px."""
        ax.add_patch(Rectangle((x, y), 0.56, 0.42, fc="white", ec=ec, lw=1.4))
        ax.add_patch(Rectangle((x, y), 0.56, 0.09, fc="#C9B79C", ec="none"))
        ax.add_patch(Rectangle((x + px, y + 0.09), 0.09, 0.14, fc=INK, ec="none"))
        ax.add_patch(Rectangle((x, y), 0.56, 0.42, fill=False, ec=ec, lw=1.4))

    ax.text(0.05, 2.22, "While learning (from video without buttons)", fontsize=FS, fontweight="bold", va="center")
    two(0.05, 1.5, 0.1, BLUE)
    two(0.7, 1.5, 0.3, BLUE)
    ax.text(0.33, 1.38, "frame", ha="center", va="center", fontsize=FS_S)
    ax.text(0.98, 1.38, "next frame", ha="center", va="center", fontsize=FS_S)
    box(ax, 1.55, 1.48, 0.85, 0.46, "what\nchanged?", fc=T_GREY, ec=GREY)
    arrow(ax, (1.28, 1.71), (1.53, 1.71), BLUE, 1.0)
    box(ax, 2.68, 1.52, 0.62, 0.38, "1 of 8", fc=T_ORANGE, ec=ORANGE, bold=True)
    ax.text(2.99, 1.38, "latent action", ha="center", va="center", fontsize=FS_S, color="#9A6A00")
    arrow(ax, (2.42, 1.71), (2.66, 1.71), ORANGE, 1.0)
    box(ax, 3.58, 1.48, 0.85, 0.46, "rebuild\nnext frame", fc=T_GREY, ec=GREY)
    arrow(ax, (3.32, 1.71), (3.56, 1.71), ORANGE, 1.0)
    ax.plot([0.33, 0.33, 4.0], [1.94, 2.06, 2.06], color=BLUE, lw=0.9)
    arrow(ax, (4.0, 2.06), (4.0, 1.95), BLUE, 0.9)
    two(4.72, 1.5, 0.29, RED)
    arrow(ax, (4.45, 1.71), (4.7, 1.71), RED, 1.0)
    ax.text(5.0, 1.38, "compare", ha="center", va="center", fontsize=FS_S, color=RED)
    ax.plot([0.05, 5.45], [1.2, 1.2], color=LIGHT, lw=0.8)
    ax.text(0.05, 1.03, "While playing", fontsize=FS, fontweight="bold", va="center")
    two(0.05, 0.3, 0.1, BLUE)
    ax.text(0.33, 0.17, "any picture", ha="center", va="center", fontsize=FS_S)
    ax.text(1.98, 0.17, "you press a button", ha="center", va="center", fontsize=FS_S, color="#9A6A00")
    box(ax, 1.67, 0.32, 0.62, 0.38, "3", fc=T_ORANGE, ec=ORANGE, bold=True)
    box(ax, 2.75, 0.28, 1.2, 0.46, "video model", fc=T_GREY, ec=GREY, bold=True)
    arrow(ax, (2.31, 0.51), (2.73, 0.51), ORANGE, 1.0)
    ax.plot([0.33, 0.33, 3.35], [0.74, 0.88, 0.88], color=BLUE, lw=0.9)
    arrow(ax, (3.35, 0.88), (3.35, 0.75), BLUE, 0.9)
    two(4.4, 0.3, 0.3, RED)
    arrow(ax, (3.97, 0.51), (4.38, 0.51), RED, 1.0)
    ax.text(4.68, 0.17, "a frame nobody filmed", ha="center", va="center", fontsize=FS_S, color=RED)
    save(fig, "l50_genie.pdf", log)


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
