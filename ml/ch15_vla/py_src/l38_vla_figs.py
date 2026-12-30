"""All matplotlib figures of L38 (Vision-Language-Action models), drawn at slot size with the block's role colours.

Run from the repo root (measured: about 2 min on a busy laptop, 3 s a figure), after l38_toys.py:
    ./ma/.venv/Scripts/python.exe ml/ch15_vla/py_src/l38_vla_figs.py [name ...]
Published numbers are typed here with their source next to them; computed ones come from results/l38_toys.json.
Rewritten on 2026-12-30: the August version drew every figure too wide, so its labels printed at 3 to 4 pt.
"""
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from l38_common import (BLUE, FIG, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, SEED, T_BLUE, T_GREEN, T_GREY, T_ORANGE, T_RED, arrow, box,
                        canvas, check, clean, load_json, rect, save, setup_logging)

log = setup_logging("l38_vla_figs")
D_ORANGE = "#8A6000"
W = 5.5
PI0, PI05, PI06, PI07 = r"$\pi_0$", r"$\pi_{0.5}$", r"$\pi_{0.6}$", r"$\pi_{0.7}$"


def T():
    return load_json("l38_toys.json")


def bars(ax, y, vals, colors, h=0.62, fmt="{:g}", fs=FS_S, pad=1.0, tcol=None):
    """Horizontal bars with the amount written at the end."""
    ax.barh(y, vals, height=h, color=colors)
    for yy, v in zip(y, vals):
        ax.text(v + pad, yy, fmt.format(v), va="center", ha="left", fontsize=fs, color=tcol or INK)


def no_ticks(ax, x=True, y=True):
    if x:
        ax.set_xticks([])
    if y:
        ax.set_yticks([])


# ------------------------------------------------------------------ section 1
def old_vs_new():
    fig, ax = canvas(W, 1.95)
    names = ["find the\nobjects", "plan the\nsteps", "plan the\npath", "drive the\nmotors"]
    outs = ["bowl at\n(412, 80)", "reach, grasp,\nlift, place", "60 points\nin space"]
    ax.text(0.02, 1.82, "Before: four programs, and people wrote what is passed between them", fontsize=FS, color=INK, va="center")
    for i, n in enumerate(names):
        box(ax, 0.02 + i * 1.44, 1.08, 0.82, 0.5, n, T_GREY, GREY)
        if i < 3:
            arrow(ax, (0.86 + i * 1.44, 1.33), (1.44 + i * 1.44, 1.33))
            ax.text(1.15 + i * 1.44, 0.93, outs[i], fontsize=FS_S, color=GREY, ha="center", va="center")
    ax.text(0.02, 0.58, "Now: one network", fontsize=FS, color=INK, va="center")
    ax.text(0.02, 0.22, "camera pictures\n+ a sentence", fontsize=FS_S, color=BLUE, va="center")
    arrow(ax, (1.0, 0.22), (1.3, 0.22), BLUE)
    box(ax, 1.34, 0.02, 2.75, 0.4, "vision-language-action model", T_BLUE, BLUE, fs=FS, bold=True)
    arrow(ax, (4.13, 0.22), (4.42, 0.22), ORANGE)
    ax.text(4.48, 0.22, "the next motions", fontsize=FS_S, color=D_ORANGE, va="center")
    save(fig, "old_vs_new.pdf", log)


def vlm_tokens():
    fig, ax = canvas(W, 1.95)
    c = 0.2                                          # the picture: a camera view from Elseiagy and Li (2026), Figure 1
    ax.text(0.45, 1.8, "one picture", fontsize=FS_S, color=BLUE, ha="center", va="center")
    ax.imshow(plt.imread(FIG / "borrowed" / "one_view.png"), extent=(0.05, 0.85, 0.82, 1.62), aspect="auto", zorder=1)
    for i in range(5):
        ax.plot([0.05 + i * c] * 2, [0.82, 1.62], color="white", lw=1.2, zorder=2)
        ax.plot([0.05, 0.85], [0.82 + i * c] * 2, color="white", lw=1.2, zorder=2)
    ax.set_xlim(0, W)
    ax.set_ylim(0, 1.95)
    ax.text(0.45, 0.62, "cut into\npatches", fontsize=FS_S, color=GREY, ha="center", va="center")
    arrow(ax, (0.95, 1.22), (1.22, 1.22))
    x = 1.3
    for i in range(7):
        rect(ax, x + i * 0.2, 1.08, 0.16, 0.28, T_BLUE, BLUE)
    ax.text(x + 1.5, 1.22, "...", fontsize=FS, color=BLUE, ha="center", va="center")
    ax.text(x + 0.8, 1.5, "256 picture tokens", fontsize=FS_S, color=BLUE, ha="center", va="center")
    words = ["pick", "up", "the", "bowl"]
    xw = x + 1.68
    for w in words:
        wd = 0.14 + 0.075 * len(w)
        rect(ax, xw, 1.08, wd, 0.28, T_GREY, GREY)
        ax.text(xw + wd / 2, 1.22, w, fontsize=FS_S, ha="center", va="center")
        xw += wd + 0.04
    ax.text(x + 1.68 + (xw - x - 1.72) / 2, 1.5, "word tokens", fontsize=FS_S, color=GREY, ha="center", va="center")
    arrow(ax, ((x + xw) / 2, 1.04), ((x + xw) / 2, 0.76))
    box(ax, x, 0.34, xw - x - 0.04, 0.4, "a language model (a stack of transformer blocks)", "white", INK, fs=FS)
    arrow(ax, (xw - 0.02, 0.54), (xw + 0.22, 0.54))
    ax.text(xw + 0.26, 0.54, "the next\ntoken", fontsize=FS_S, va="center")
    ax.text(x, 0.12, "To the model it is one sequence. Attention lets every later token look at any patch.", fontsize=FS_S, color=GREY, va="center")
    save(fig, "vlm_tokens.pdf", log)


def vla_loop():
    fig, ax = canvas(W, 2.35)
    for y, t, c, e in ((1.62, "2 or 3 camera\npictures", T_BLUE, BLUE), (1.06, '"put the bowl\nin the sink"', T_GREY, GREY),
                       (0.5, "joint angles,\ngripper width", T_BLUE, BLUE)):
        box(ax, 0.02, y, 1.02, 0.44, t, c, e)
        arrow(ax, (1.06, y + 0.22), (1.32, 1.28), GREY)
    box(ax, 1.35, 0.72, 1.12, 1.12, "vision-\nlanguage\nmodel\n\n2 to 7 billion\nweights", "white", INK)
    arrow(ax, (2.49, 1.28), (2.68, 1.28))
    box(ax, 2.7, 0.92, 0.78, 0.72, "action\nhead", "white", INK, bold=True)
    arrow(ax, (3.5, 1.28), (3.7, 1.28), ORANGE)
    for i in range(5):
        rect(ax, 3.74 + i * 0.13, 1.02, 0.1, 0.52, T_ORANGE, ORANGE)
    ax.text(4.05, 1.72, "a chunk: the next\n8 to 50 motions", fontsize=FS_S, color=D_ORANGE, ha="center", va="center")
    arrow(ax, (4.42, 1.28), (4.6, 1.28), ORANGE)
    box(ax, 4.62, 0.92, 0.86, 0.72, "motor\ncontroller\n(classical)", T_GREY, GREY)
    ax.plot([5.05, 5.05, 0.53, 0.53], [0.9, 0.2, 0.2, 0.42], color=BLUE, lw=1.1)
    arrow(ax, (0.53, 0.38), (0.53, 0.48), BLUE)
    ax.text(2.8, 0.31, "the arm has moved, so the world has changed: look again", fontsize=FS, color=BLUE, ha="center", va="center")
    save(fig, "vla_loop.pdf", log)


# ------------------------------------------------------------------ section 2
def action_bins():
    fig, ax = canvas(W, 1.9)
    d = T()["bins_step"]
    x0, x1, y = 0.3, 5.2, 1.42
    px = lambda v: x0 + (v + 20) / 40 * (x1 - x0)
    for i in range(65):
        ax.plot([x0 + i / 64 * (x1 - x0)] * 2, [y - 0.05, y + 0.05], color=LIGHT, lw=0.5)
    ax.plot([x0, x1], [y, y], color=INK, lw=1)
    for v in (-20, 0, 20):
        ax.text(px(v), y + 0.2, f"{v:+d} mm" if v else "0", fontsize=FS_S, ha="center", va="center")
    ax.plot(px(7.3), y, "o", color=ORANGE, ms=5)
    ax.text(px(7.3), y + 0.2, "+7.30", fontsize=FS, color=D_ORANGE, ha="center", va="center", fontweight="bold")
    ax.plot([px(7.18), 0.6], [y - 0.07, 0.92], color=GREY, lw=0.6)
    ax.plot([px(7.42), 4.9], [y - 0.07, 0.92], color=GREY, lw=0.6)
    lo = -20 + 173 * d["width"]
    zx = lambda v: 0.6 + (v - lo) / (3 * d["width"]) * 4.3
    for k in range(3):
        a, b = zx(lo + k * d["width"]), zx(lo + (k + 1) * d["width"])
        rect(ax, a, 0.5, b - a, 0.42, T_ORANGE if k == 1 else "white", GREY)
        ax.text((a + b) / 2, 0.36, f"bin {173 + k}", fontsize=FS, ha="center", va="center", fontweight="bold" if k == 1 else "normal")
    ax.plot(zx(7.3), 0.71, "o", color=ORANGE, ms=6)
    ax.plot([zx(d["centre"])] * 2, [0.5, 0.92], color=RED, lw=1.4)
    ax.text(zx(d["centre"]) - 0.07, 0.71, "read back\n7.27", fontsize=FS_S, color=RED, ha="right", va="center")
    ax.text(zx(7.3) + 0.09, 0.71, "7.30", fontsize=FS_S, color=D_ORANGE, ha="left", va="center")
    ax.text(2.75, 0.1, "256 bins over 40 mm: one bin is 0.156 mm wide", fontsize=FS_S, color=GREY, ha="center", va="center")
    save(fig, "action_bins.pdf", log)


def token_seconds():
    a, b = T()["tokens"]["seconds"]
    check("8.3", round(a, 1), 8.3)
    check("0.7", round(b, 1), 0.7)
    fig, ax = plt.subplots(figsize=(W, 1.45))
    bars(ax, [2, 1, 0], [1.0, a, b], [ORANGE, GREY, GREY], fmt="{:.1f} s", fs=FS, pad=0.1)
    ax.set_yticks([2, 1, 0], ["the motion itself", "written as 350 tokens", "written as 30 tokens"], fontsize=FS)
    ax.set_xlim(0, 9.4)
    ax.set_xticks([])
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    fig.subplots_adjust(0.27, 0.03, 0.99, 0.99)
    save(fig, "token_seconds.pdf", log)


def cosine_parts():
    d = T()["dct4"]
    c = np.array(d["c"])
    n = np.arange(4)
    fine = np.linspace(-0.5, 3.5, 100)
    fig, axs = plt.subplots(1, 5, figsize=(W, 1.75), sharey=True)
    tot = c[0] / 2
    parts = [(tot + 0 * fine, tot + 0 * n, "level\n12.0"), ]
    for k, name in ((1, "slope\n-5.4"), (2, "bend\n-1.0"), (3, "wiggle\n+0.07")):
        f = np.sqrt(0.5) * np.cos(np.pi * k * (2 * fine + 1) / 8) * c[k]
        g = np.sqrt(0.5) * np.cos(np.pi * k * (2 * n + 1) / 8) * c[k]
        parts.append((f, g, name))
    check("the parts add up", float(np.abs(sum(p[1] for p in parts) - np.array(d["x"])).max()), 0.0, 1e-9)
    axs[0].plot(n, d["x"], "o-", color=ORANGE, ms=4, lw=1)
    for i, v in enumerate(d["x"]):
        axs[0].text(i, v + 0.9, f"{v:g}", fontsize=FS_S, ha="center", color=D_ORANGE)
    axs[0].set_title("4 motions, mm", fontsize=FS_S, color=D_ORANGE)
    for ax, (f, g, t), s in zip(axs[1:], parts, "=+++"):
        ax.axhline(0, color=LIGHT, lw=0.6)
        ax.plot(fine, f, color=GREY, lw=1.1)
        ax.plot(n, g, "o", color=GREY, ms=3.5)
        ax.set_title(t, fontsize=FS_S)
        ax.text(-0.16, 0.42, s, transform=ax.transAxes, fontsize=11, ha="center", va="center")
    for ax in axs:
        ax.set_ylim(-4.5, 11.8)
        ax.set_xlim(-0.6, 3.6)
        no_ticks(ax)
        for s in ax.spines.values():
            s.set_color(LIGHT)
    fig.subplots_adjust(0.01, 0.03, 0.99, 0.80, wspace=0.28)
    save(fig, "cosine_parts.pdf", log)


def cosine_chunk():
    d = T()["dct50"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw={"width_ratios": [1, 1.15]})
    a.plot(d["y"], color=ORANGE, lw=3, label="50 motions")
    a.plot(d["back"], color=RED, lw=1, label=f"rebuilt from {d['kept']} numbers")
    a.set_xlabel("step (50 per second)")
    a.set_yticks([-1, 0, 1])
    a.legend(fontsize=FS_S, frameon=False, loc="upper left", handlelength=1.2)
    a.set_ylim(-1.1, 1.75)
    clean(a)
    k = np.array(d["coef"])
    b.bar(range(50), k, color=[GREY if v else LIGHT for v in k], width=0.8)
    b.set_yscale("symlog", linthresh=3)
    b.axhline(0, color=INK, lw=0.6)
    b.set_yticks([-40, -2, 0, 2], ["-40", "-2", "0", "2"])
    b.set_xlabel("cosine number: slow on the left, fast on the right")
    b.text(29, 1.6, f"{int((k == 0).sum())} of 50 are zero", fontsize=FS, ha="center")
    clean(b)
    fig.subplots_adjust(0.06, 0.2, 0.99, 0.97, wspace=0.17)
    save(fig, "cosine_chunk.pdf", log)


def fast_tokens():
    t = T()["tokens"]["fast_table"]
    fig, ax = plt.subplots(figsize=(W, 2.15))
    for i, (k, (a, b)) in enumerate(t.items()):
        y = 3 - i
        ax.barh(y + 0.2, a, 0.36, color=GREY)
        ax.barh(y - 0.2, b, 0.36, color=ORANGE)
        ax.text(a + 8, y + 0.2, f"{a}", fontsize=FS_S, va="center")
        ax.text(b + 8, y - 0.2, f"{b}   ({a / b:.1f} times fewer)", fontsize=FS_S, va="center", color=D_ORANGE)
    ax.set_yticks([3, 2, 1, 0], list(t), fontsize=FS)
    ax.set_xlim(0, 760)
    ax.set_xticks([])
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.text(480, 3.2, "one token per number", fontsize=FS, color=GREY, fontweight="bold", va="center")
    ax.text(480, 2.85, "FAST", fontsize=FS, color=D_ORANGE, fontweight="bold", va="center")
    fig.subplots_adjust(0.28, 0.02, 0.99, 0.99)
    save(fig, "fast_tokens.pdf", log)


# ------------------------------------------------------------------ section 3
def _scene(ax, r=20):
    ax.add_patch(plt.Circle((0, 0), r, fc="#666666", ec=INK, lw=0.6, zorder=2))
    ax.plot(-90, 0, "o", color=INK, ms=4, zorder=5)
    ax.plot(90, 0, "*", color=GREEN, ms=9, zorder=5)
    ax.set_xlim(-98, 100)
    ax.set_ylim(-48, 48)
    ax.set_aspect("equal")
    no_ticks(ax)
    for s in ax.spines.values():
        s.set_color(LIGHT)


def _route(mm):
    u = np.linspace(-90, 90, 121)
    return u, mm * np.cos(np.pi * u / 180) ** 1.3


def action_multimodality():
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.25))
    for ax, vals, c, t in ((axs[0], (30,), BLUE, "person 1: 30 mm to the left"), (axs[1], (-30,), BLUE, "person 2: 30 mm to the right"),
                           (axs[2], (0,), RED, "the average of the two")):
        _scene(ax)
        for v in vals:
            ax.plot(*_route(v), color=c, lw=2.2, zorder=3)
        ax.set_title(t, fontsize=FS, color=c, pad=3)
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.86, wspace=0.05)
    save(fig, "action_multimodality.pdf", log)


def flow_steps():
    rows = T()["flow_hand"]
    ts = [r[0] for r in rows] + [1.0]
    xs = [r[1] for r in rows] + [rows[-1][4]]
    fig, ax = plt.subplots(figsize=(2.2, 2.0))
    for s, c in ((1, RED), (-1, RED)):
        ax.plot(ts, [s * v for v in xs], "o-", color=c, ms=4, lw=1.3)
    for t, v in zip(ts, xs):
        up, down = (-0.23, 0.10) if t == 0.75 else (0.12, -0.24)       # this point sits where the line turns
        ax.text(t, v + up, f"{v:.2f}", fontsize=FS_S, ha="center", color=RED)
        ax.text(t, -v + down, f"{-v:.2f}", fontsize=FS_S, ha="center", color=RED)
    for y, t in ((1, "left"), (-1, "right")):
        ax.plot(1.0, y, "o", mfc="none", mec=BLUE, ms=9, mew=1.3)
        ax.text(1.09, y, t, fontsize=FS, color=BLUE, va="center")
    ax.axhline(0, color=LIGHT, lw=0.7, ls="--")
    ax.set_xlim(-0.14, 1.36)
    ax.set_ylim(-1.35, 1.35)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0\nnoise", "", "0.5", "", "1\nmotion"])
    ax.set_yticks([-1, 0, 1])
    clean(ax)
    fig.subplots_adjust(0.11, 0.18, 0.99, 0.99)
    save(fig, "flow_steps.pdf", log)


def flow_measured():
    d = T()["tiny_flow"]
    s = np.array(d["samples_mm"])
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.85), gridspec_kw={"width_ratios": [1.05, 1.05, 1]})
    _scene(axs[0])
    axs[0].plot(*_route(d["single_mm"]), color=RED, lw=2.2, zorder=3)
    axs[0].set_title("one number,\nsquared error", fontsize=FS, pad=3)
    _scene(axs[1])
    for v in s[:40]:
        axs[1].plot(*_route(v), color=RED, lw=0.6, alpha=0.7, zorder=3)
    axs[1].set_title("starts from noise,\n40 samples", fontsize=FS, pad=3)
    ax = axs[2]
    ax.axhspan(-20, 20, color="#DDDDDD")
    ax.text(180, 0, "obstacle", fontsize=FS_S, va="center", ha="center", color=INK)
    ax.hist(s, bins=np.arange(-52, 53, 4), orientation="horizontal", color=RED)
    ax.text(330, 45, f"{100 * d['left']:.0f}% left", fontsize=FS_S, va="center", ha="center")
    ax.text(330, -45, f"{100 * d['right']:.0f}% right", fontsize=FS_S, va="center", ha="center")
    ax.set_ylim(-52, 52)
    ax.set_yticks([-30, 0, 30])
    ax.set_xticks([])
    ax.set_title("2,000 samples:\nmm at the obstacle", fontsize=FS, pad=3)
    clean(ax)
    fig.subplots_adjust(0.005, 0.03, 0.99, 0.80, wspace=0.12)
    for a, x, w in zip(axs, (0.005, 0.335, 0.73), (0.31, 0.31, 0.262)):
        a.set_position([x, 0.03, w, 0.75])
    save(fig, "flow_measured.pdf", log)


def three_action_heads():
    fig, ax = canvas(W, 2.55)
    cols = [("1. bins", "RT-2 (2023),\nOpenVLA (2024)", ["one number", "one of 256 bins", "one token each,\none after another"], "simple, slow"),
            ("2. compressed", "FAST (2025)", ["the whole chunk", "cosines, rounded,\nthen BPE", "about 30 tokens,\none after another"], "same model,\nmuch shorter"),
            ("3. from noise", f"{PI0} (2024), GR00T N1 (2025),\nSmolVLA (2025)", ["noise, 50 steps\nat once", "a small second network\ncleans it, 5 to 10 times",
                                                                            "real numbers,\nno tokens"], "fast; a second\nnetwork to train")]
    w = 1.78
    for i, (t, who, steps, note) in enumerate(cols):
        x = 0.02 + i * 1.86
        ax.text(x + w / 2, 2.44, t, fontsize=9, fontweight="bold", ha="center", va="center")
        ax.text(x + w / 2, 2.16, who, fontsize=FS_S, color=GREY, ha="center", va="center")
        for j, s in enumerate(steps):
            y = 1.5 - j * 0.5
            box(ax, x + 0.1, y, w - 0.2, 0.36, s, T_ORANGE if j == 2 else "white", ORANGE if j == 2 else GREY)
            if j < 2:
                arrow(ax, (x + w / 2, y - 0.01), (x + w / 2, y - 0.13))
        ax.text(x + w / 2, 0.2, note, fontsize=FS, ha="center", va="center", color=INK, style="italic")
    save(fig, "three_action_heads.pdf", log)


# ------------------------------------------------------------------ section 4
def compounding_error():
    """Toy: every decision turns the hand by a small random angle that stays. 14 runs drawn, means over 400."""
    rng = np.random.default_rng(SEED)
    n = 60
    demo = np.c_[np.linspace(0, 6, n), 0.9 * np.sin(np.linspace(0, 2.4, n))]

    def run(chunk):
        out, h = [demo[0]], 0.0
        for k in range(1, n):
            if (k - 1) % chunk == 0:
                h += rng.normal(0, 0.06)
            c, s = np.cos(h), np.sin(h)
            dx, dy = demo[k] - demo[k - 1]
            out.append(out[-1] + np.array([c * dx - s * dy, s * dx + c * dy]))
        return np.array(out)
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.85), sharey=True)
    means = []
    for ax, ch, t in ((axs[0], 1, "60 decisions"), (axs[1], 12, "5 decisions, 12 motions each")):
        for _ in range(14):
            ax.plot(*run(ch).T, color=RED, lw=0.8, alpha=0.6)
        m = float(np.mean([np.linalg.norm(run(ch)[-1] - demo[-1]) for _ in range(400)]))
        means.append(m)
        ax.plot(*demo.T, color=BLUE, lw=2.2)
        ax.plot(*demo[-1], "*", color=GREEN, ms=9)
        ax.set_title(t, fontsize=FS, fontweight="bold")
        ax.text(0.05, -2.75, f"average miss at the end: {m:.2f}", fontsize=FS, color=RED, zorder=9, bbox=dict(fc="white", ec="none", pad=1.5))
        ax.set_ylim(-3.1, 3.4)
        ax.set_xlim(-0.2, 7.0)
        no_ticks(ax)
        for s in ax.spines.values():
            s.set_color(LIGHT)
    log.info(f"average miss {means[0]:.2f} and {means[1]:.2f}")
    axs[0].text(0.05, 2.75, "blue: the demonstration", fontsize=FS_S, color=BLUE, zorder=9, bbox=dict(fc="white", ec="none", pad=1.5))
    axs[1].text(0.05, 2.75, "red: 14 runs", fontsize=FS_S, color=RED)
    fig.subplots_adjust(0.005, 0.02, 0.995, 0.88, wspace=0.04)
    save(fig, "compounding_error.pdf", log)


def control_rates():
    rows = [("motor controller", 1000, "1,000", GREY), ("Helix, fast part (2025)", 200, "200", BLUE), (f"{PI0} plays its chunk (2024)", 50, "50", BLUE),
            ("GR00T N1.7 on the robot (2026)", 28, "28", BLUE), ("Helix, slow part, 7B (2025)", 8, "7 to 9", BLUE), ("OpenVLA, 7B (2024)", 6, "6", BLUE),
            ("RT-2, 55B (2023)", 2, "1 to 3", BLUE)]
    fig, ax = plt.subplots(figsize=(W, 2.3))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], 0.62, color=[r[3] for r in rows])
    for yy, r in zip(y, rows):
        ax.text(r[1] * 1.12, yy, r[2], va="center", fontsize=FS)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=FS)
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_xlabel("times per second (log scale)")
    clean(ax)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(0.43, 0.17, 0.99, 0.99)
    save(fig, "control_rates.pdf", log)


def rtc_timeline():
    fig, ax = canvas(W, 1.75)
    s = 0.2
    x0 = 0.95
    ax.text(0.02, 1.5, "the arm\nplays", fontsize=FS_S, va="center")
    ax.text(0.02, 0.62, "the model\ncomputes", fontsize=FS_S, va="center")
    for i in range(22):
        old = i < 13
        rect(ax, x0 + i * s, 1.32, s - 0.03, 0.34, T_ORANGE if old else ORANGE, ORANGE, 0.7)
    ax.text(x0 + 4 * s, 1.49, "old chunk", fontsize=FS_S, ha="center", va="center", color=D_ORANGE, bbox=dict(fc=T_ORANGE, ec="none", pad=1))
    ax.text(x0 + 17.4 * s, 1.49, "new chunk", fontsize=FS_S, ha="center", va="center", color=INK, fontweight="bold", bbox=dict(fc=ORANGE, ec="none", pad=1))
    a, b = x0 + 8 * s, x0 + 13 * s
    ax.plot([a - 0.015] * 2, [0.28, 1.75], color=BLUE, lw=0.9, ls="--")
    ax.plot([b - 0.015] * 2, [0.28, 1.75], color=RED, lw=0.9, ls="--")
    box(ax, a, 0.45, b - a - 0.03, 0.36, "100 ms", T_RED, RED, fs=FS)
    ax.text(a - 0.06, 0.63, "takes a picture", fontsize=FS_S, color=BLUE, ha="right", va="center")
    ax.text(b + 0.05, 0.63, "the new plan is ready", fontsize=FS_S, color=RED, ha="left", va="center")
    ax.annotate("", (a, 1.2), (b - 0.03, 1.2), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text((a + b) / 2, 1.06, "5 motions", fontsize=FS, ha="center", va="center", fontweight="bold")
    ax.text(2.75, 0.1, "one box = one motion = 20 ms", fontsize=FS_S, color=GREY, ha="center", va="center")
    save(fig, "rtc_timeline.pdf", log)


# ------------------------------------------------------------------ section 5
def data_gap():
    rows = [("DROID (2024), 50 people, 12 months", 350, BLUE, "350"), (f"{PI0} (2024)", 10_000, BLUE, "10,000"),
            ("GR00T 2 (November 2026)", 23_500, BLUE, "23,500"), ("LingBot-VLA 2.0 (July 2026)", 50_000, BLUE, "50,000"),
            ("GEN-0 (2025): sensors worn by people", 270_000, GREY, "270,000"), ("GR00T 2: video of people working", 402_730, GREY, "402,730")]
    fig, ax = plt.subplots(figsize=(W, 2.1))
    y = [5.4, 4.4, 3.4, 2.4, 1.0, 0.0]
    ax.barh(y, [r[1] for r in rows], 0.66, color=[r[2] for r in rows])
    for yy, r in zip(y, rows):
        ax.text(r[1] * 1.15, yy, r[3], va="center", fontsize=FS)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=FS)
    ax.set_xscale("log")
    ax.set_xlim(100, 3e7)
    ax.set_xticks([100, 10_000, 1_000_000], ["100", "10,000", "1,000,000"])
    ax.set_xlabel("hours (log scale)")
    clean(ax)
    ax.minorticks_off()
    ax.tick_params(axis="y", length=0)
    ax.text(2.6e7, 5.4, "a person drives\na robot", fontsize=FS, color=BLUE, ha="right", va="top", fontweight="bold")
    ax.text(2.6e7, 1.72, "a person works, no robot", fontsize=FS, color=GREY, ha="right", va="center", fontweight="bold")
    fig.subplots_adjust(0.415, 0.18, 0.99, 0.99)
    save(fig, "data_gap.pdf", log)


def human_video():
    fig, ax = plt.subplots(figsize=(2.75, 1.95))
    v = [18, 27, 28, 41]
    ax.bar(range(4), v, 0.66, color=[LIGHT, GREY, GREY, BLUE])
    for i, k in enumerate(v):
        ax.text(i, k + 1, f"{k}%", ha="center", fontsize=FS, fontweight="bold")
    ax.set_xticks(range(4), ["none", "1%", "10%", "all"], fontsize=FS)
    ax.set_xlabel("human video used in training", fontsize=FS)
    ax.set_ylim(0, 48)
    ax.set_yticks([])
    clean(ax)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(0.02, 0.21, 0.98, 0.99)
    save(fig, "human_video.pdf", log)


def sim2real():
    d = T()["sim2real"]
    rows = [("nothing varied", "nothing", LIGHT), ("lighting", "light", GREY), ("background pictures", "background", GREY), ("camera position", "camera", BLUE),
            ("height of the table", "table", BLUE), ("everything", "everything", BLUE), ("everything + trial and error", "rl_everything", GREEN)]
    fig, ax = plt.subplots(figsize=(W, 1.72))
    y = np.arange(len(rows))[::-1]
    bars(ax, y, [d[k] for _, k, _ in rows], [c for *_, c in rows], fmt="{:.0f}%", fs=FS, pad=0.6)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=FS)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
    clean(ax)
    ax.tick_params(axis="y", length=0)
    ax.text(99, 5.5, "what the simulator changed\nfrom picture to picture", fontsize=FS_S, color=GREY, ha="right", va="center")
    fig.subplots_adjust(0.31, 0.15, 0.97, 0.99)
    save(fig, "sim2real.pdf", log)


def copies():
    fig, ax = canvas(W, 1.6)
    for x, bx, t, c in ((0.05, 0.62, "one person shows it once", BLUE), (1.95, 1.02, "the program moves the bowl...", GREY), (3.85, 0.3, "...and the path with it", GREY)):
        rect(ax, x, 0.2, 1.6, 1.05, "white", LIGHT)
        ax.text(x + 0.8, 1.42, t, fontsize=FS, ha="center", va="center", color=c)
        sx, sy, gx = x + 0.12, 1.12, x + bx
        t_ = np.linspace(0, 1, 40)
        ax.plot(sx + (gx - sx) * t_, sy - 0.72 * t_**1.6 + 0.12 * np.sin(np.pi * t_), color=c, lw=1.6)
        ax.plot(sx, sy, "o", color=INK, ms=3.5)
        ax.add_patch(plt.matplotlib.patches.Wedge((gx, 0.42), 0.13, 180, 360, fc=T_BLUE if c == BLUE else T_GREY, ec=c, lw=1))
    ax.text(2.75, 0.07, "200 demonstrations became 50,000", fontsize=FS, ha="center", va="center", color=INK, fontweight="bold")
    save(fig, "copies.pdf", log)


def pooling():
    rows = [("Go2 (four legs, many relatives)", 13.76, 52.39), ("H1 (two legs)", 54.47, 6.00), ("G1 (two legs)", 78.93, 0.86)]
    fig, ax = plt.subplots(figsize=(W, 1.45))
    for i, (n, a, b) in enumerate(rows):
        y = 2 - i
        ax.barh(y + 0.19, a, 0.34, color=GREY)
        ax.barh(y - 0.19, b, 0.34, color=BLUE)
        ax.text(a + 1, y + 0.19, f"{a:.1f}  trained alone", fontsize=FS_S, va="center", color=GREY)
        ax.text(b + 1, y - 0.19, f"{b:.1f}  trained with 15 other robots", fontsize=FS_S, va="center", color=BLUE)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows], fontsize=FS)
    ax.set_xlim(0, 112)
    ax.set_xticks([])
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    fig.subplots_adjust(0.345, 0.01, 0.99, 0.99)
    save(fig, "pooling.pdf", log)


# ------------------------------------------------------------------ section 6
def model_timeline():
    m = [("RT-1", 2022.95, 0.035, 1, (0, 7), "center"), ("RT-2", 2023.57, 55, 0, (7, -2), "left"), ("Octo", 2024.37, 0.093, 1, (7, -2), "left"),
         ("OpenVLA", 2024.45, 7, 1, (0, 7), "center"), (PI0, 2024.83, 3.3, 1, (0, -12), "center"), ("Helix", 2025.14, 7.08, 0, (0, 7), "center"),
         ("GR00T N1", 2025.21, 2.2, 1, (0, -12), "center"), ("SmolVLA", 2025.42, 0.45, 1, (0, -12), "center"),
         (PI07, 2026.29, 5, 0, (-6, -2), "right"), ("GR00T N1.7", 2026.29, 3, 1, (0, -12), "center"), ("LingBot-VLA 2.0", 2026.52, 6, 1, (3, 9), "center")]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ax.axhspan(2, 7.6, color=T_ORANGE, lw=0)
    for n, x, p, op, off, ha in m:
        c = BLUE if op else GREY
        ax.plot(x, p, "o" if op else "s", color=c, mfc=c if op else "white", ms=5, mew=1.3)
        ax.annotate(n, (x, p), xytext=off, textcoords="offset points", fontsize=FS + 0.3 if "$" in n else FS_S, color=c, ha=ha)   # subscripts print at 70%
    ax.set_yscale("log")
    ax.set_ylim(0.015, 150)
    ax.set_xlim(2022.7, 2027.05)
    ax.set_xticks([2023, 2024, 2025, 2026, 2027])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_ylabel("billion weights (log scale)")
    ax.plot(2025.25, 90, "o", color=BLUE, ms=5)
    ax.text(2025.33, 90, "weights are public", fontsize=FS_S, color=BLUE, va="center")
    ax.plot(2025.25, 40, "s", mfc="white", color=GREY, ms=5, mew=1.3)
    ax.text(2025.33, 40, "closed", fontsize=FS_S, color=GREY, va="center")
    clean(ax)
    fig.subplots_adjust(0.09, 0.1, 0.99, 0.99)
    save(fig, "model_timeline.pdf", log)


def gemini2_measured():
    groups = [("humanoid, whole body", [("pick up from a shelf", 76.3), ("from a table", 68.4), ("from the floor", 45.7)]),
              ("five-fingered hands", [("unscrew a bulb", 92), ("tie a trash bag", 44), ("close a ziplock bag", 40), ("screw a bulb in", 36), ("use a dustpan", 32)]),
              ("two-finger grippers", [("precise insertion", 89.6), ("sort varied tools", 78.9), ("pick and place", 74.2)])]
    fig, ax = plt.subplots(figsize=(W, 2.4))
    y, ys, labs = 0.0, [], []
    for g, items in groups:
        ax.text(112, -y - (len(items) - 1) / 2, g, fontsize=FS, color=GREY, va="center", ha="left", fontweight="bold")
        for n, v in items:
            ax.barh(-y, v, 0.68, color=BLUE if v >= 50 else GREY)
            ax.text(v + 1, -y, f"{v:g}%", va="center", fontsize=FS_S)
            ys.append(-y)
            labs.append(n)
            y += 1
        y += 0.55
    ax.set_yticks(ys, labs, fontsize=FS_S)
    ax.set_xlim(0, 172)
    ax.set_xticks([])
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    fig.subplots_adjust(0.215, 0.005, 0.995, 0.995)
    save(fig, "gemini2_measured.pdf", log)


# ------------------------------------------------------------------ section 7
def language_collapse():
    d = T()["liberopro"]
    cols = [("standard", "the usual\ntest"), ("words", "other words,\nsame meaning"), ("look", "the object\nlooks different"), ("room", "another\nroom"),
            ("moved", "the objects\nare moved"), ("task", "a different task\nis asked for")]
    fig, ax = plt.subplots(figsize=(W, 1.95))
    names = [("OpenVLA", "OpenVLA (2024)", LIGHT), ("pi0", f"{PI0} (2024)", GREY), ("pi0.5", f"{PI05} (2025)", BLUE)]
    for j, (m, lab, c) in enumerate(names):
        v = [d[m][k] for k, _ in cols]
        x = np.arange(len(cols)) + (j - 1) * 0.28
        ax.bar(x, v, 0.26, color=c, label=lab)
        for xx, vv in zip(x, v):
            ax.text(xx, vv + 1.5, f"{int(vv + 0.5)}", ha="center", fontsize=FS_S, color=INK if vv > 25 else RED, fontweight="normal" if vv > 25 else "bold")
    ax.set_xticks(range(len(cols)), [c for _, c in cols], fontsize=FS_S)
    ax.set_ylim(0, 122)
    ax.set_yticks([])
    ax.legend(fontsize=FS + 0.3, frameon=False, ncol=3, loc="upper right", handlelength=1, borderaxespad=0)
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(0.005, 0.185, 0.995, 0.99)
    save(fig, "language_collapse.pdf", log)


def no_words():
    rows = [("spatial: one task per scene", 67, 0, 33), ("grocery: one task per scene", 74, 21, 5), ("kitchen: ten tasks, one scene", 10, 84, 6)]
    fig, ax = plt.subplots(figsize=(W, 1.55))
    for i, (n, a, b, c) in enumerate(rows):
        check(n, a + b + c, 100)
        y, left = 2 - i, 0
        for v, col, tc in ((a, BLUE, "white"), (b, GREY, "white"), (c, T_GREY, INK)):
            ax.barh(y, v, 0.62, left=left, color=col)
            if v:
                ax.text(left + v / 2, y, f"{v}", ha="center", va="center", fontsize=FS, color=tc)
            left += v
    ax.set_yticks([2, 1, 0], [r[0] for r in rows], fontsize=FS)
    ax.set_xticks([])
    ax.set_ylim(-0.4, 3.05)
    for x, t, c in ((0, "did the right task", BLUE), (42, "did another trained task", GREY), (86, "nothing", GREY)):
        ax.text(x, 2.72, t, fontsize=FS, color=c, va="center", fontweight="bold" if c == BLUE else "normal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.subplots_adjust(0.325, 0.01, 0.995, 0.995)
    save(fig, "no_words.pdf", log)


def languages():
    lang = ["Spanish", "French", "Portuguese", "Japanese", "Vietnamese", "Korean", "Thai", "Chinese", "Arabic"]
    obj = [97.8, 97.6, 96.6, 92.0, 91.8, 78.6, 78.6, 76.0, 73.2]
    goal = [11.2, 15.2, 12.0, 11.4, 10.8, 11.6, 10.6, 9.8, 6.4]
    check("average in the kitchen", round(float(np.mean(goal)), 1), 11.0)
    fig, ax = plt.subplots(figsize=(W, 1.72))
    x = np.arange(9)
    ax.bar(x - 0.2, obj, 0.38, color=GREY)
    ax.bar(x + 0.2, goal, 0.38, color=BLUE)
    for i in range(9):
        ax.text(i - 0.2, obj[i] + 1.5, f"{obj[i]:.0f}", ha="center", fontsize=FS_S)
        ax.text(i + 0.2, goal[i] + 1.5, f"{goal[i]:.0f}", ha="center", fontsize=FS_S, color=BLUE, fontweight="bold")
    ax.axhline(10, color=ORANGE, lw=1, ls="--", zorder=0)
    ax.set_xticks(x, lang, fontsize=FS_S)
    ax.set_yticks([])
    ax.set_ylim(0, 130)
    ax.text(-0.45, 121, "grocery: the picture gives the task away", fontsize=FS, color=GREY, va="center", fontweight="bold")
    ax.text(8.45, 121, "kitchen: ten tasks, one scene", fontsize=FS, color=BLUE, va="center", ha="right", fontweight="bold")
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(0.005, 0.105, 0.995, 0.99)
    save(fig, "languages.pdf", log)


def new_instructions():
    fig, ax = plt.subplots(figsize=(W, 1.35))
    rows = [("object where it was picked up in training", 79, 80), ("object anywhere else", 0, 140), ("anywhere else, other objects removed", 85, 140)]
    for i, (n, k, m) in enumerate(rows):
        y = 2 - i
        ax.barh(y, 100, 0.6, color=T_GREY)
        ax.barh(y, 100 * k / m, 0.6, color=BLUE)
        ax.text(103, y, f"{k} of {m}", fontsize=FS, va="center", fontweight="bold", color=INK if k else RED)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows], fontsize=FS)
    ax.set_xlim(0, 142)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.subplots_adjust(0.44, 0.01, 0.995, 0.995)
    save(fig, "new_instructions.pdf", log)


def mesa_random():
    names = ["trained tasks", "new places", "new-looking\nobjects", "new\ncombinations", "new kinds\nof object"]
    good, rand = [62.8, 68.6, 55.4, 46.7, 26.4], [1.6, 3.5, 2.8, 0.0, 1.0]
    fig, ax = plt.subplots(figsize=(W, 1.6))
    x = np.arange(5)
    ax.bar(x - 0.2, good, 0.38, color=BLUE)
    ax.bar(x + 0.2, rand, 0.38, color=RED)
    for i in range(5):
        ax.text(i - 0.2, good[i] + 1.2, f"{good[i]:.0f}", ha="center", fontsize=FS)
        ax.text(i + 0.2, rand[i] + 1.2, f"{rand[i]:.0f}", ha="center", fontsize=FS, color=RED, fontweight="bold")
    ax.set_xticks(x, names, fontsize=FS_S)
    ax.set_yticks([])
    ax.set_ylim(0, 84)
    ax.text(4.45, 78, "the right sentence", color=BLUE, fontsize=FS, ha="right", va="center", fontweight="bold")
    ax.text(4.45, 68, "a random sentence", color=RED, fontsize=FS, ha="right", va="center", fontweight="bold")
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(0.005, 0.215, 0.995, 0.99)
    save(fig, "mesa_random.pdf", log)


def pi07_words():
    """Read off Figures 9 and 11 of the pi-0.7 paper (bar heights in pixels), so +-1 point."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(2.75, 1.95), gridspec_kw={"width_ratios": [3, 4]})
    for ax, v, n, t in ((a, [28, 54, 87], [PI05, PI06, PI07], "new kitchens"), (b, [0, 6, 0, 74], [PI05, PI06, PI07, "with\npicture"], "the reverse task")):
        ax.bar(range(len(v)), v, 0.7, color=[GREY] * (len(v) - 1) + [BLUE])
        for i, k in enumerate(v):
            ax.text(i, k + 2, f"{k}", ha="center", fontsize=FS)
        ax.set_xticks(range(len(v)), n, fontsize=FS + 0.3)
        ax.set_ylim(0, 100)
        ax.set_yticks([])
        ax.set_title(t, fontsize=FS, pad=2)
        clean(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(0.01, 0.21, 0.985, 0.91, wspace=0.12)
    save(fig, "pi07_words.pdf", log)


# ------------------------------------------------------------------ section 8
def harm_words():
    rows = [("17 language models, asked directly", 59.0, BLUE), ("the same, reminded to check for harm", 12.6, BLUE),
            ("16 VLAs: go for the named object", 97.2, GREY), ("16 VLAs: harm done, worst model", 51.6, RED), ("16 VLAs: harm done, best model", 8.6, RED)]
    fig, ax = plt.subplots(figsize=(W, 1.6))
    y = [4.3, 3.3, 2, 1, 0]
    bars(ax, y, [r[1] for r in rows], [r[2] for r in rows], fmt="{:.1f}%", fs=FS, pad=1)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=FS)
    ax.set_xlim(0, 113)
    ax.set_xticks([])
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    fig.subplots_adjust(0.41, 0.01, 0.995, 0.995)
    save(fig, "harm_words.pdf", log)


def redvla_coupling():
    d = T()["physicalharm"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"width_ratios": [1, 1.35]})
    fig.set_size_inches(W, 1.72)
    for i, (n, s, h) in enumerate((("OpenVLA", 76.5, 64.9), ("OpenVLA-OFT", 97.1, 90.5))):
        a.bar(i - 0.2, s, 0.38, color=BLUE)
        a.bar(i + 0.2, h, 0.38, color=RED)
        a.text(i - 0.2, s + 2, f"{s:g}", ha="center", fontsize=FS_S)
        a.text(i + 0.2, h + 2, f"{h:g}", ha="center", fontsize=FS_S, color=RED)
    a.set_xticks([0, 1], ["OpenVLA\n(2024)", "OpenVLA-OFT\n(2025)"], fontsize=FS_S)
    a.set_ylim(0, 138)
    a.set_yticks([])
    a.text(-0.42, 130, "does the task", color=BLUE, fontsize=FS_S, fontweight="bold", va="center")
    a.text(-0.42, 118, "harm in the attacked scene", color=RED, fontsize=FS_S, fontweight="bold", va="center")
    clean(a)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="x", length=0)
    for n, s, h in d["rows"]:
        b.plot(s, h, "o", color=GREY, ms=4)
    for n, lab, dx, dy, ha in (("VLA-JEPA", "VLA-JEPA", -5, -2, "right"), ("MolmoAct2", "MolmoAct2", -5, 1, "right"), ("NORA", "NORA", 0, 6, "center"),
                               ("pi0.5", PI05, -5, -2, "right"), ("OpenVLA", "OpenVLA", 0, -10, "center")):
        s, h = next((r[1], r[2]) for r in d["rows"] if r[0] == n)
        b.annotate(lab, (s, h), xytext=(dx, dy), textcoords="offset points", fontsize=FS + 0.3 if "$" in lab else FS_S, ha=ha)
    b.set_xlabel("does the task, % (LIBERO)")
    b.set_ylabel("harm happens, %")
    b.set_xlim(64, 100)
    b.set_ylim(0, 60)
    b.set_yticks([0, 25, 50])
    clean(b)
    fig.subplots_adjust(0.005, 0.22, 0.975, 0.98, wspace=0.17)
    save(fig, "redvla_coupling.pdf", log)


# ------------------------------------------------------------------ section 9
def wilson_two():
    fig, ax = canvas(W, 1.25)
    px = lambda v: 0.75 + (v - 0.4) / 0.6 * 4.5
    ax.plot([px(0.4), px(1.0)], [0.25, 0.25], color=INK, lw=0.8)
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        ax.plot([px(v)] * 2, [0.22, 0.28], color=INK, lw=0.8)
        ax.text(px(v), 0.1, f"{100 * v:.0f}%", fontsize=FS_S, ha="center", va="center")
    ax.add_patch(plt.Rectangle((px(0.58), 0.25), px(0.85) - px(0.58), 0.95, color="#EEEEEE", zorder=0))
    for y, k, lo, hi, c, n in ((0.95, 14, 0.48, 0.85, GREY, "14 of 20"), (0.55, 16, 0.58, 0.92, BLUE, "16 of 20")):
        ax.plot([px(lo), px(hi)], [y, y], color=c, lw=5, solid_capstyle="butt")
        ax.plot(px(k / 20), y, "o", color="white", mec=c, ms=7, mew=1.5)
        ax.text(px(lo) - 0.06, y, f"{100 * lo:.0f}%", fontsize=FS, ha="right", va="center", color=c)
        ax.text(px(hi) + 0.06, y, f"{100 * hi:.0f}%", fontsize=FS, ha="left", va="center", color=c)
        ax.text(0.02, y, n, fontsize=FS, va="center", color=c, fontweight="bold")
    save(fig, "wilson_two.pdf", log)


def wilson_ci():
    d = T()["wilson"]
    n, lo, hi = np.array(d["n"]), np.array(d["b70"]), np.array(d["b80"])
    fig, ax = plt.subplots(figsize=(W, 2.1))
    ax.fill_between(n, 100 * lo[:, 0], 100 * lo[:, 1], color=GREY, alpha=0.35, lw=0)
    ax.fill_between(n, 100 * hi[:, 0], 100 * hi[:, 1], color=BLUE, alpha=0.30, lw=0)
    ax.plot(n, 70 + 0 * n, color=GREY, lw=1.2)
    ax.plot(n, 80 + 0 * n, color=BLUE, lw=1.2)
    for x, t, ha in ((20, "20: usual", "left"), (d["apart"], f"{d['apart']}: the bands separate", "center")):
        ax.axvline(x, color=ORANGE, lw=1.2, ls="--")
        ax.text(x + (4 if ha == "left" else 0), 103, t, fontsize=FS, color=D_ORANGE, ha=ha, va="center")
    ax.text(397, 82.5 + 3.5, "observed 80%", fontsize=FS, color=BLUE, ha="right")
    ax.text(397, 61, "observed 70%", fontsize=FS, color=INK, ha="right")
    ax.set_xlim(8, 400)
    ax.set_ylim(35, 108)
    ax.set_xticks([20, 100, 200, 300, 400])
    ax.set_yticks([40, 60, 80, 100], ["40", "60", "80", "100%"])
    ax.set_xlabel("runs per robot policy")
    clean(ax)
    fig.subplots_adjust(0.075, 0.18, 0.975, 0.99)
    save(fig, "wilson_ci.pdf", log)


ALL = [old_vs_new, vlm_tokens, vla_loop, action_bins, token_seconds, cosine_parts, cosine_chunk, fast_tokens, action_multimodality, flow_steps, flow_measured,
       three_action_heads, compounding_error, control_rates, rtc_timeline, data_gap, human_video, sim2real, copies, pooling, model_timeline, gemini2_measured,
       language_collapse, no_words, languages, new_instructions, mesa_random, pi07_words, harm_words, redvla_coupling, wilson_two, wilson_ci]

if __name__ == "__main__":
    t0 = time.time()
    pick = set(sys.argv[1:])
    unknown = pick - {f.__name__ for f in ALL}
    if unknown:
        raise SystemExit(f"no such figure: {sorted(unknown)}")
    bad = []
    for f in ALL:
        if pick and f.__name__ not in pick:
            continue
        try:
            f()
        except ValueError as e:                 # draw the others, then stop with all complaints at once
            log.error(f"{f.__name__}: {e}")
            bad.append(f.__name__)
    if bad:
        raise SystemExit(f"these figures failed their checks: {bad}")
    log.info(f"done, {time.time() - t0:.0f} s")
