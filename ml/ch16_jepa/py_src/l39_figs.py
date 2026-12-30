"""Figures of deck L39 (JEPA: the objective) that need no training: schematics, by-hand examples, numbers copied from I-JEPA.

Measured figures (collapse, leaves, protections) come from tiny_jepa_figs.py. Every number a slide prints goes through check().
Run (about 15 s):  ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/l39_figs.py
"""
import math
import sys
import time

import numpy as np

from jepa_common import (BLUE, FIG, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, ROOT, SEED, T_BLUE, T_GREEN, T_GREY, T_ORANGE,
                         T_RED, Rectangle, arrow, box, canvas, check, clean, matrix, plt, rect, save, setup_logging)

log = setup_logging("l39_figs")
W = 5.5


def block_map(name, current):
    """The six decks and two practicals of the block; the current one is filled."""
    fig, ax = canvas(W, 1.55)
    items = [("L49", "Physical AI", "the whole\npicture"), ("L38", "VLA models", "see, read,\nact"),
             ("L50", "World models", "you can\nwatch"), ("L39", "JEPA", "the\nobjective"),
             ("L40", "JEPA", "worlds and\nplans"), ("L51", "JEPA in 2026", "what is\nsettled")]
    w, gap = 0.83, 0.1
    for i, (num, title, sub) in enumerate(items):
        x, on = 0.02 + i * (w + gap), num == current
        box(ax, x, 0.42, w, 1.0, fc=T_RED if on else T_GREY, ec=RED if on else LIGHT, lw=1.6 if on else 0.8)
        ax.text(x + w / 2, 1.24, num, ha="center", va="center", fontsize=FS, fontweight="bold", color=RED if on else GREY)
        ax.text(x + w / 2, 1.02, title, ha="center", va="center", fontsize=FS_S, color=INK)
        ax.text(x + w / 2, 0.7, sub, ha="center", va="center", fontsize=FS_S, color=GREY)
        if i < 5:
            arrow(ax, (x + w + 0.01, 0.92), (x + w + gap - 0.01, 0.92), ms=6)
    ax.text(0.02 + 3 * (w + gap) + w / 2, 0.2, "practical:\ntiny JEPA", ha="center", va="center", fontsize=FS_S, color=GREY)
    ax.text(0.02 + 4 * (w + gap) + w / 2, 0.2, "practical:\ntiny world model", ha="center", va="center", fontsize=FS_S, color=GREY)
    save(fig, name, log)


def average_ball():
    """Two equally likely futures; the squared-error answer is the grey middle. One pixel, by hand."""
    fig, ax = canvas(W, 1.95)
    def film(x, y, left, right, title, col):
        rect(ax, x, y, 0.95, 0.62, "white", col, 1.1)
        ax.plot([x + 0.12, x + 0.83], [y + 0.13] * 2, color=GREY, lw=1.2)
        for cx, a in ((0.25, left), (0.7, right)):
            if a:
                ax.add_patch(plt.Circle((x + cx, y + 0.27), 0.115, color=INK, alpha=a, lw=0))
        ax.text(x + 0.475, y + 0.73, title, ha="center", fontsize=FS_S, color=col)
    film(0.05, 1.05, 1, 0, "real: half the films", BLUE)
    film(0.05, 0.1, 0, 1, "real: the other half", BLUE)
    arrow(ax, (1.1, 1.3), (1.5, 1.05)); arrow(ax, (1.1, 0.5), (1.5, 0.8))
    film(1.55, 0.6, 0.5, 0.5, "best guess", RED)
    ax2 = fig.add_axes([0.575, 0.22, 0.40, 0.62])
    g = np.linspace(0, 1, 101)
    mse = 0.5 * (g - 1) ** 2 + 0.5 * g ** 2
    for v, want in ((0, 0.5), (0.5, 0.25), (1, 0.5)):
        check(f"mse at {v}", 0.5 * (v - 1) ** 2 + 0.5 * v ** 2, want)
    ax2.plot(g, mse, color=RED, lw=1.8)
    for v, m, lab, dy, ha in ((0, 0.5, "always 0: 0.50", 0.03, "left"), (1, 0.5, "always 1: 0.50", 0.03, "right"), (0.5, 0.25, "grey 0.5: 0.25", -0.07, "center")):
        ax2.plot([v], [m], "o", color=RED, ms=4)
        ax2.text(v, m + dy, lab, ha=ha, fontsize=FS_S, color=INK)
    ax2.set(xlim=(-0.04, 1.04), ylim=(0.14, 0.6), xlabel="guess for one pixel on the left spot", ylabel="mean squared error")
    clean(ax2)
    save(fig, "l39_average.pdf", log)


def _io(ax, x, label, fc, ec, y=0.08):
    box(ax, x, y, 1.05, 0.42, label, fc=fc, ec=ec)


def arch_match():
    fig, ax = canvas(W, 2.1)
    for x, lab in ((1.2, "picture"), (3.25, "its caption")):
        _io(ax, x, lab, T_BLUE, BLUE)
        arrow(ax, (x + 0.525, 0.5), (x + 0.525, 0.78))
        box(ax, x, 0.78, 1.05, 0.4, "encoder", fc="white")
        arrow(ax, (x + 0.525, 1.18), (x + 0.525, 1.45))
        box(ax, x, 1.45, 1.05, 0.36, "[0.2, -0.1, ...]", fc=T_GREY)
    arrow(ax, (2.3, 1.63), (3.2, 1.63), color=RED, style="<|-|>", lw=1.4)
    ax.text(2.75, 1.86, "loss: are they close?", ha="center", fontsize=FS, color=RED, fontweight="bold")
    save(fig, "l39_arch_match.pdf", log)


def arch_rebuild():
    fig, ax = canvas(W, 2.1)
    _io(ax, 0.3, "visible part", T_BLUE, BLUE)
    arrow(ax, (0.825, 0.5), (0.825, 0.78)); box(ax, 0.3, 0.78, 1.05, 0.4, "encoder")
    arrow(ax, (0.825, 1.18), (0.825, 1.45)); box(ax, 0.3, 1.45, 1.05, 0.36, "[0.2, -0.1, ...]", fc=T_GREY)
    arrow(ax, (1.35, 1.63), (1.85, 1.63)); box(ax, 1.85, 1.43, 1.05, 0.4, "decoder")
    arrow(ax, (2.9, 1.63), (3.4, 1.63)); box(ax, 3.4, 1.42, 1.25, 0.42, "guessed pixels", fc=T_RED, ec=RED)
    box(ax, 3.4, 0.08, 1.25, 0.42, "hidden part:\nreal pixels", fc=T_BLUE, ec=BLUE)
    arrow(ax, (4.02, 0.52), (4.02, 1.4), color=RED, style="<|-|>", lw=1.4)
    ax.text(3.9, 0.96, "loss: every pixel", ha="right", va="center", fontsize=FS, color=RED, fontweight="bold")
    save(fig, "l39_arch_rebuild.pdf", log)


def arch_jepa():
    fig, ax = canvas(W, 2.1)
    _io(ax, 0.3, "visible part", T_BLUE, BLUE)
    arrow(ax, (0.825, 0.5), (0.825, 0.78)); box(ax, 0.3, 0.78, 1.05, 0.4, "encoder")
    arrow(ax, (0.825, 1.18), (0.825, 1.45)); box(ax, 0.3, 1.45, 1.05, 0.36, "$s_x$", fc=T_GREY, fs=FS)
    arrow(ax, (1.35, 1.63), (1.65, 1.63)); box(ax, 1.65, 1.43, 0.95, 0.4, "predictor")
    arrow(ax, (2.6, 1.63), (2.9, 1.63)); box(ax, 2.9, 1.45, 0.8, 0.36, "guess", fc=T_RED, ec=RED)
    box(ax, 4.25, 0.08, 1.05, 0.42, "hidden part", fc=T_BLUE, ec=BLUE)
    arrow(ax, (4.775, 0.5), (4.775, 0.78)); box(ax, 4.25, 0.78, 1.05, 0.4, "encoder")
    arrow(ax, (4.775, 1.18), (4.775, 1.45)); box(ax, 4.25, 1.45, 1.05, 0.36, "$s_y$", fc=T_GREY, fs=FS)
    arrow(ax, (3.72, 1.63), (4.23, 1.63), color=RED, style="<|-|>", lw=1.4)
    ax.text(3.85, 1.93, "loss: distance between representations", ha="center", fontsize=FS, color=RED, fontweight="bold")
    ax.text(2.8, 0.72, "no decoder,\nno pixels to pay for", ha="center", va="center", fontsize=FS, color=GREY, style="italic")
    save(fig, "l39_arch_jepa.pdf", log)


def jepa_step():
    """One JEPA step with 2 numbers per representation."""
    sx, P, sy = np.array([1.0, 2.0]), np.array([[0.5, 0.0], [0.0, 1.0]]), np.array([0.7, 1.6])
    g = P @ sx
    check("guess", [round(float(v), 2) for v in g], [0.5, 2.0])
    check("loss", round(float(((g - sy) ** 2).sum()), 2), 0.20)
    fig, ax = canvas(W, 1.5)
    c = 0.42
    def col(x, v, fc, lab, colr):
        matrix(ax, x, 1.1, [[a] for a in v], cell=c, h=0.36, fc=fc, ec=colr, fs=FS)
        ax.text(x + c / 2, 1.23, lab, ha="center", fontsize=FS, color=colr)
    col(0.25, sx, T_GREY, "$s_x$", INK)
    ax.text(0.92, 0.74, "×", ha="center", va="center", fontsize=11)
    matrix(ax, 1.15, 1.1, P.tolist(), cell=c, h=0.36, fs=FS)
    ax.text(1.57, 1.23, "predictor", ha="center", fontsize=FS)
    ax.text(2.25, 0.74, "=", ha="center", va="center", fontsize=11)
    col(2.5, g, T_RED, "guess", RED)
    col(3.5, sy, T_BLUE, "$s_y$", BLUE)
    arrow(ax, (2.98, 0.74), (3.44, 0.74), color=RED, style="<|-|>")
    ax.text(4.12, 0.92, "$(0.5-0.7)^2=0.04$", va="center", fontsize=FS)
    ax.text(4.12, 0.56, "$(2.0-1.6)^2=0.16$", va="center", fontsize=FS)
    ax.text(4.12, 0.17, "loss = 0.20", va="center", fontsize=FS, color=RED, fontweight="bold")
    save(fig, "l39_step.pdf", log)


def energy():
    x = np.linspace(-3, 3, 400)
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.14, wspace=0.08)
    for a, y, t, c in ((axes[0], 0.9 * (x ** 2 - 1.6) ** 2 + 0.25, "healthy", GREEN), (axes[1], np.full_like(x, 0.3), "collapsed", RED)):
        a.plot(x, y, color=c, lw=1.8); a.set(ylim=(0, 6.5), xticks=[], yticks=[]); a.set_title(t, color=c, fontweight="bold")
        a.set_xlabel("all pairs (x, y)"); clean(a)
    axes[0].set_ylabel("prediction error")
    for v in (-1.265, 1.265):
        axes[0].plot([v], [0.25], "o", color=BLUE, ms=5)
    axes[0].text(0, 3.4, "high for pairs\nthat don't belong", ha="center", fontsize=FS_S, color=GREY)
    axes[0].text(1.75, 0.9, "real pairs", fontsize=FS_S, color=BLUE)
    axes[1].text(0, 3.0, "low for everything:\nit tells nothing apart", ha="center", fontsize=FS_S, color=GREY)
    save(fig, "l39_energy.pdf", log)


def ema():
    """The student jumps from 1 to 2; the teacher follows with m = 0.996."""
    m = 0.996
    n = np.arange(0, 1001)
    t = 2 - m ** n
    check("after 1", round(float(t[1]), 3), 1.004); check("after 100", round(float(t[100]), 2), 1.33); check("after 1000", round(float(t[1000]), 2), 1.98)
    half = math.log(2) / -math.log(m)
    check("half way", round(half), 173)
    fig, ax = plt.subplots(figsize=(3.2, 1.9)); fig.subplots_adjust(left=0.13, right=0.97, top=0.95, bottom=0.21)
    ax.plot([0, 0, 1000], [1, 2, 2], color=GREY, lw=1.4); ax.plot(n, t, color=RED, lw=1.8)
    ax.text(1000, 2.04, "student weight", ha="right", fontsize=FS_S, color=GREY); ax.text(330, 1.6, "teacher weight", fontsize=FS_S, color=RED)
    ax.plot([half], [1.5], "o", color=RED, ms=4); ax.text(half + 25, 1.44, "half way after 173 steps", fontsize=FS_S)
    ax.set(xlabel="training step", ylim=(0.95, 2.15)); clean(ax)
    save(fig, "l39_ema.pdf", log)


def spread_by_hand():
    """Spread, correlation and VICReg penalty (missing spread, averaged, plus squared covariances off the diagonal over 2) of three batches."""
    sets = {"healthy": [[1, 1], [1, -1], [-1, 1], [-1, -1]], "collapsed": [[0.1, 0.2]] * 4, "one number, copied": [[1, 1], [1, 1], [-1, -1], [-1, -1]]}
    want = {"healthy": (1.0, 1.0, 0.0), "collapsed": (0.0, 0.0, None), "one number, copied": (1.0, 1.0, 1.0)}; penalties = {"healthy": 0, "collapsed": 1, "one number, copied": 1}
    fig, ax = canvas(W, 2.1)
    for k, (name, z) in enumerate(sets.items()):
        a = np.array(z, float); sd = a.std(0); cov = ((a - a.mean(0)).prod(1)).mean()
        corr = None if sd.min() < 1e-9 else cov / sd.prod()
        check(name, (round(float(sd[0]), 2), round(float(sd[1]), 2), None if corr is None else round(float(corr), 2)), want[name])
        penalty = float(np.maximum(1 - sd, 0).mean() + 2 * cov ** 2 / 2); check(f"penalty {name}", round(penalty, 2), penalties[name])
        x, col = 0.1 + k * 1.85, GREEN if k == 0 else RED
        ax.text(x + 0.8, 1.99, name, ha="center", va="center", fontsize=FS, color=col, fontweight="bold")
        matrix(ax, x + 0.38, 1.83, z, cell=0.42, h=0.22, fc=T_GREY)
        ax.text(x + 0.33, 1.39, "4 pictures", rotation=90, ha="right", va="center", fontsize=FS_S, color=GREY)
        ax.text(x + 0.8, 0.73, f"spread: {sd[0]:.0f} and {sd[1]:.0f}", ha="center", fontsize=FS, color=INK if sd[0] else RED)
        ax.text(x + 0.8, 0.09, f"penalty: {penalties[name]}", ha="center", fontsize=FS, color=col, fontweight="bold")
        ax.text(x + 0.8, 0.49, "correlation: " + ("none" if corr is None else f"{corr:.0f}"), ha="center", fontsize=FS, color=RED if corr == 1 else INK)
    save(fig, "l39_spread.pdf", log)


def masking():
    img = plt.imread(ROOT / "ml" / "ch12_vlm" / "fig" / "img" / "yerevan_market.jpg")
    H, Wd = img.shape[:2]; side = min(H, Wd); img = img[(H - side) // 2:(H + side) // 2, (Wd - side) // 2:(Wd + side) // 2]
    rng = np.random.default_rng(SEED); n = 14; check("patches", (224 // 16) ** 2, 196)
    T = np.zeros((4, n, n), bool)
    for k in range(4):
        s, r = rng.uniform(0.15, 0.2), rng.uniform(0.75, 1.5); h = round(math.sqrt(s * n * n * r)); w = round(math.sqrt(s * n * n / r))
        y0, x0 = rng.integers(0, n - h + 1), rng.integers(0, n - w + 1); T[k, y0:y0 + h, x0:x0 + w] = True
    C = np.ones((n, n), bool); C[:, :1] = False; C &= ~T.any(0)
    log.info(f"masking example: targets {[int(t.sum()) for t in T]} patches, context {int(C.sum())} of {n * n} ({C.mean():.0%})")
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.95)); fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.01, wspace=0.04)
    show = [(np.ones((n, n), bool), "the picture, 196 patches", INK), (T.any(0), "4 targets to predict", RED), (C, "what the model sees", BLUE)]
    small = np.array(img)[::max(1, side // 420), ::max(1, side // 420)]
    for a, (M, t, c) in zip(axes, show):
        a.imshow(small, extent=(0, n, n, 0)); a.set_title(t, color=c, fontsize=FS); a.set(xticks=[], yticks=[])
        a.imshow(np.dstack([np.ones((n, n, 3)), (~M).astype(float)]), extent=(0, n, n, 0), interpolation="nearest")
        for v in range(n + 1):
            a.axhline(v, color="white", lw=0.3); a.axvline(v, color="white", lw=0.3)
    for t in T:
        ys, xs = np.where(t); axes[1].add_patch(Rectangle((xs.min(), ys.min()), np.ptp(xs) + 1, np.ptp(ys) + 1, fc="none", ec=RED, lw=1.3))
    save(fig, "l39_masking.pdf", log)
    return [int(t.sum()) for t in T], int(C.sum())


def hide():
    """The four masking schemes of I-JEPA, table 6: blue visible context, red targets, on 14 x 14 patches."""
    n = 14; out = []
    def block(share, ratio=1.0):
        h, w = round(math.sqrt(share * n * n * ratio)), round(math.sqrt(share * n * n / ratio)); m = np.zeros((n, n), bool); y, x = rng.integers(0, n - h + 1), rng.integers(0, n - w + 1); m[y:y + h, x:x + w] = True; return m
    for seed in range(SEED, SEED + 100):                  # the first draw that leaves about as much visible as the average, 25%
        rng = np.random.default_rng(seed); t = np.zeros((n, n), bool)
        for _ in range(4):
            t |= block(rng.uniform(0.15, 0.2), rng.uniform(0.75, 1.5))
        c = block(rng.uniform(0.85, 1.0)) & ~t
        if 0.23 <= c.mean() <= 0.29:
            break
    else:
        raise ValueError("no typical draw found")
    out.append(("4 large blocks", t, c)); t = block(0.6); out.append(("one block", t, ~t))
    t = np.zeros(n * n, bool); t[rng.permutation(n * n)[:round(0.6 * n * n)]] = True; t = t.reshape(n, n); out.append(("random patches", t, ~t))
    c = np.zeros((n, n), bool); c[:7, :7] = True; out.append(("3 of 4 quarters", ~c, c)); check("quarter", c.mean(), 0.25)
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.6)); fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02, wspace=0.12)
    from matplotlib.colors import to_rgb
    for a, (name, tt, cc) in zip(axes, out):
        im = np.ones((n, n, 3)); im[tt] = to_rgb("#F0A3AA"); im[cc] = to_rgb(BLUE); a.imshow(im, extent=(0, n, n, 0), interpolation="nearest"); a.set_title(name, fontsize=FS); a.set(xticks=[], yticks=[])
        for v in range(n + 1):
            a.axhline(v, color="white", lw=0.4); a.axvline(v, color="white", lw=0.4)
        log.info(f"hide: {name} visible {cc.mean():.0%}")
    save(fig, "l39_hide.pdf", log)


def ablations():
    """I-JEPA (Assran et al., 2023), tables 6 and 7: linear evaluation on 1% of ImageNet."""
    fig, ax = plt.subplots(figsize=(3.4, 2.1)); fig.subplots_adjust(left=0.135, right=0.99, top=0.96, bottom=0.24)
    b = ax.bar(["4 large\nblocks", "one\nblock", "random\npatches", "3 of 4\nquarters"], [54.2, 20.2, 17.6, 15.5], color=[RED, LIGHT, LIGHT, GREY], width=0.62)
    ax.bar_label(b, fmt="%.1f", padding=2, fontsize=FS, fontweight="bold"); ax.set(ylim=(0, 64), ylabel="accuracy (%)"); clean(ax)
    save(fig, "l39_abl_masking.pdf", log)
    fig, ax = plt.subplots(figsize=(3.0, 2.05)); fig.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.24)
    b = ax.bar(["representation\n(500 epochs)", "pixels\n(800 epochs)"], [66.9, 40.7], color=[RED, GREY], width=0.55)
    ax.bar_label(b, fmt="%.1f", padding=2, fontsize=FS + 1, fontweight="bold"); ax.set(ylim=(0, 78), ylabel="accuracy (%)"); clean(ax)
    check("gap", round(66.9 - 40.7, 1), 26.2); check("more training", round(800 / 500 - 1, 2), 0.6)
    save(fig, "l39_abl_target.pdf", log)


def efficiency():
    """I-JEPA (2023), table 1: linear evaluation on ImageNet-1k against pretraining epochs."""
    pts = [("MAE", 1600, 77.2, GREY, (0, -11), "center"), ("data2vec", 1600, 77.3, GREY, (0, 6), "center"), ("CAE", 1600, 78.1, GREY, (0, 6), "center"),
           ("iBOT", 250, 81.0, BLUE, (4, -12), "left"), ("DINO", 300, 80.1, BLUE, (6, -2), "left"), ("I-JEPA, large", 300, 79.3, RED, (6, -2), "left"),
           ("I-JEPA, larger pictures", 300, 81.1, RED, (6, 2), "left")]
    fig, ax = plt.subplots(figsize=(3.3, 2.2)); fig.subplots_adjust(left=0.13, right=0.985, top=0.97, bottom=0.19)
    for nme, ep, acc, c, off, ha in pts:
        ax.plot([ep], [acc], "o", color=c, ms=6); ax.annotate(f"{nme} {acc}", (ep, acc), textcoords="offset points", xytext=off, ha=ha, fontsize=FS_S, color=c if c != GREY else INK)
    ax.set(xlim=(100, 2050), xticks=[500, 1000, 1500, 2000], ylim=(76.4, 81.9), xlabel="passes over ImageNet (epochs)", ylabel="accuracy (%)"); clean(ax)
    save(fig, "l39_efficiency.pdf", log)


if __name__ == "__main__":
    t0 = time.time()
    for deck in ("L39", "L40", "L51") if len(sys.argv) == 1 or "block_map" in sys.argv else ():
        block_map(f"block_map_{deck}.pdf", deck)
    for draw in (average_ball, arch_match, arch_rebuild, arch_jepa, jepa_step, energy, ema, spread_by_hand, masking, hide, ablations, efficiency):
        if len(sys.argv) == 1 or draw.__name__ in sys.argv[1:]:          # names on the command line: only these figures
            draw()
    log.info(f"done in {time.time() - t0:.0f} s")
