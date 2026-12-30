"""Figures of deck L51 (JEPA in 2026): by-hand examples and small synthetic pictures; paper numbers carry their source in the docstring.

Run (about 20 s; names on the command line draw only those):  ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/l51_figs.py
"""
import sys

import numpy as np

from jepa_common import (BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, SEED, T_BLUE, T_GREY, T_ORANGE, T_RED,
                         arrow, box, canvas, check, clean, plt, save, setup_logging)

log = setup_logging("l51_figs")
W = 5.5


def sigreg(z, directions=256, seed=SEED):
    """The function of the slide "The whole idea in code", in numpy: mean distance of the shadows from a bell curve (Epps-Pulley)."""
    d = np.random.default_rng(seed).normal(size=(directions, z.shape[1])); d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = np.linspace(-4, 4, 33); bell = np.exp(-t ** 2 / 2); shadow = z @ d.T
    wave = np.exp(1j * shadow[:, :, None] * t).mean(0)
    return float((np.abs(wave - bell) ** 2 * bell).sum(1).mean() * (t[1] - t[0]))


def one_recipe():
    """LeWorldModel in four exams. Mind the Gap (Caselli et al., July 2026, arXiv 2607.12547v2) section 3.1; SLIM: Strohm et al. (October 2026, 2610.03137) abstract."""
    fig, ax = plt.subplots(figsize=(W, 1.9)); fig.subplots_adjust(left=0.09, right=0.99, top=0.97, bottom=0.25)
    b = ax.bar(["push a T,\n25 steps to the goal", "push a T,\n50 steps", "push a T,\n75 steps", "push one of several\nsmall objects"], [94.0, 52.7, 18.0, 0.3], color=[RED] * 4, width=0.55)
    ax.bar_label(b, labels=["94%", "53%", "18%", "0.3%"], padding=2, fontsize=FS + 1, fontweight="bold"); ax.set(ylim=(0, 112), ylabel="success (%)"); clean(ax)
    save(fig, "l51_exams.pdf", log)


def worlds():
    """LeWorldModel (Maes et al., 2026, arXiv 2603.19312v3), figure 6: its score, the best other method, random actions."""
    fig, ax = plt.subplots(figsize=(W, 1.85)); fig.subplots_adjust(left=0.09, right=0.99, top=0.97, bottom=0.13); x = np.arange(4)
    for k, (n, v, c) in enumerate((("LeWorldModel", [96, 86, 74, 87], RED), ("best other method", [92, 79, 86, 100], LIGHT), ("random actions", [2, 10, 48, 0], GREY))):
        b = ax.bar(x + (k - 1) * 0.27, v, 0.25, color=c, label=n); ax.bar_label(b, padding=2, fontsize=FS, fontweight="bold")
    ax.set(xticks=x, xticklabels=["Push-T", "Reacher", "Cube", "Two-Room"], ylim=(0, 142), yticks=[0, 50, 100], ylabel="success (%)"); ax.legend(frameon=False, fontsize=FS, loc="upper center", ncol=3); clean(ax)
    save(fig, "l51_worlds.pdf", log)


def pipeline():
    fig, ax = canvas(W, 1.95)
    for x, o, s in ((0.1, "picture now", "$s_t$"), (3.55, "next picture", "$s_{t+1}$")):
        box(ax, x, 0.08, 1.0, 0.38, o, fc=T_BLUE, ec=BLUE); arrow(ax, (x + 0.5, 0.46), (x + 0.5, 0.66)); box(ax, x, 0.66, 1.0, 0.38, "encoder, 5M")
        arrow(ax, (x + 0.5, 1.04), (x + 0.5, 1.24)); box(ax, x, 1.24, 1.0, 0.36, s, fc=T_GREY, fs=FS)
    arrow(ax, (1.1, 1.42), (1.4, 1.42)); box(ax, 1.4, 1.22, 1.05, 0.4, "predictor, 10M"); arrow(ax, (2.45, 1.42), (2.7, 1.42)); box(ax, 2.7, 1.24, 0.5, 0.36, "guess", fc=T_RED, ec=RED)
    box(ax, 1.43, 0.66, 1.0, 0.36, "action $a_t$", fc=T_ORANGE, ec=ORANGE); arrow(ax, (1.93, 1.02), (1.93, 1.21), color=ORANGE, lw=1.4)
    arrow(ax, (3.21, 1.42), (3.54, 1.42), color=RED, style="<|-|>", lw=1.4); ax.text(3.1, 1.78, "loss 1: guess = truth", ha="center", va="center", fontsize=FS, color=RED, fontweight="bold")
    ax.text(5.08, 1.42, "loss 2:\nround\ncloud", ha="center", va="center", fontsize=FS, color=GREEN, fontweight="bold"); arrow(ax, (4.82, 1.42), (4.56, 1.42), color=GREEN, lw=1.4)
    save(fig, "l51_lewm.pdf", log)


def shadow_by_hand():
    """The 'one number, copied' batch of L39: each number alone looks fine, the shadow on the other diagonal is flat."""
    z = np.array([[1, 1], [1, 1], [-1, -1], [-1, -1]], float); check("spread alone", z.std(0).tolist(), [1, 1])
    a, b = z @ [0.7, 0.7], z @ [0.7, -0.7]; check("shadow 1", [round(float(v), 1) for v in a], [1.4, 1.4, -1.4, -1.4]); check("shadow 2", [abs(round(float(v), 1)) for v in b], [0, 0, 0, 0])
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.9)); fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.03, wspace=0.12)
    for ax, d, t, c in ((axes[0], np.array([0.7, 0.7]), "shadow: 1.4, 1.4, -1.4, -1.4", GREEN), (axes[1], np.array([0.7, -0.7]), "shadow: 0, 0, 0, 0", RED)):
        ax.axhline(0, color=LIGHT, lw=0.8); ax.axvline(0, color=LIGHT, lw=0.8); u = d / np.linalg.norm(d); ax.plot(*np.array([-2.3 * u, 2.3 * u]).T, color=c, lw=1.6)
        for p, n in (((1, 1), "2 pictures"), ((-1, -1), "2 pictures")):
            q = (np.array(p) @ u) * u; ax.plot(*np.array([p, q]).T, color=GREY, ls=":", lw=1); ax.plot(*p, "o", color=BLUE, ms=7); ax.plot(*q, "s", color=c, ms=5)
            ax.text(p[0] + 0.45 * np.sign(p[0]), p[1] - 0.1 * np.sign(p[1]), n, ha="left" if p[0] > 0 else "right", va="center", fontsize=FS_S, color=BLUE)
        ax.set_title(t, fontsize=FS, color=c); ax.set(xlim=(-3.3, 3.3), ylim=(-2.2, 2.2), xticks=[], yticks=[]); ax.set_aspect("equal"); [s.set_visible(False) for s in ax.spines.values()]
    save(fig, "l51_shadow_hand.pdf", log)


def clouds():
    """Four synthetic clouds of 2,000 points and one shadow each, with the value of sigreg() over 256 directions."""
    r = np.random.default_rng(SEED); n = 2000; g = r.normal(size=(n, 2)); ring = r.uniform(0, 2 * np.pi, n)
    data = [("round", g, GREEN), ("collapsed", 0.03 * g + [0.1, 0.2], RED), ("copied", np.c_[g[:, 0], g[:, 0] + 0.08 * g[:, 1]], RED), ("two clumps", np.c_[np.sign(g[:, 0]) * 1.2 + 0.25 * r.normal(size=n), 0.25 * r.normal(size=n)], RED)]
    fig, axes = plt.subplots(2, 4, figsize=(W, 2.2), gridspec_kw=dict(height_ratios=[1.5, 1])); fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.12, wspace=0.1, hspace=0.12); x = np.linspace(-3.5, 3.5, 200); out = {}
    for k, (name, z, c) in enumerate(data):
        s = sigreg(z); out[name] = s; a = axes[0, k]; a.plot(*z[:500].T, ".", ms=2.2, color=c); a.set(xlim=(-3.5, 3.5), ylim=(-2.6, 2.6), xticks=[], yticks=[]); a.set_title(f"{name}: {s:.4f}" if s < 0.01 else f"{name}: {s:.2f}", fontsize=FS, color=c, fontweight="bold")
        d = np.array([1, 0.0]) if k != 2 else np.array([1, -1]) / 2 ** 0.5
        b = axes[1, k]; b.hist(z @ d, bins=np.linspace(-3.5, 3.5, 50), density=True, color=c, alpha=0.45); b.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.2); b.set(yticks=[], xticks=[], xlim=(-3.5, 3.5), ylim=(0, 1.0)); clean(b); b.spines["left"].set_visible(False)
        b.set_xlabel("a shadow, the bell", fontsize=FS_S)
    log.info(f"sigreg values {out}"); check("round is much smaller", out["round"] < 0.02 * min(out["copied"], out["two clumps"], out["collapsed"]), True)
    check("collapsed is worst", out["collapsed"] > max(out["copied"], out["two clumps"]), True)
    wave = lambda x: round(float(np.cos(2 * np.asarray(x, float)).mean()), 2)
    check("bell", round(float(np.exp(-2)), 2), 0.14); check("flat", wave([0, 0, 0, 0]), 1.0); check("clumps", wave([1, 1, -1, -1]), -0.42); check("round points", wave(np.random.default_rng(SEED).normal(size=2000)), 0.16)
    save(fig, "l51_clouds.pdf", log)


def horizon():
    """Mind the Gap (2026), section 3 and figure 3: PushT, best configuration, mean of 3 seeds."""
    fig, ax = plt.subplots(figsize=(W, 2.0)); fig.subplots_adjust(left=0.09, right=0.99, top=0.97, bottom=0.21); x = np.arange(3)
    for k, (n, v, c) in enumerate((("one level", [94.0, 52.7, 18.0], LIGHT), ("a second level on top", [89.3, 38.7, 15.3], RED), ("second level, kept near known moves", [None, 64.0, 32.7], GREEN))):
        for i, a in enumerate(v):
            if a is not None:
                b = ax.bar(x[i] + (k - 1) * 0.27, a, 0.25, color=c, label=n if i == 1 else None); ax.bar_label(b, fmt="%.0f", padding=2, fontsize=FS, fontweight="bold")
    check("gain at 50", round(64.0 - 52.7, 1), 11.3); check("gain at 75", round(32.7 - 18.0, 1), 14.7)
    ax.set(xticks=x, xticklabels=["25 steps", "50 steps", "75 steps"], ylim=(0, 138), yticks=[0, 50, 100], ylabel="success (%)", xlabel="distance to the goal"); ax.legend(frameon=False, fontsize=FS, loc="upper right"); clean(ax)
    save(fig, "l51_horizon.pdf", log)


def depth():
    """H-JEPA (Zhang, Terver et al., AMI and NYU, October 2026, arXiv 2610.06805v2), section 4.2 and table 1: Visual AntMaze, 3 seeds, standard error."""
    fig, ax = plt.subplots(figsize=(3.1, 1.95)); fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.21)
    v, e = [18.0, 39.3, 73.3, 63.3], [3.5, 3.7, 3.5, 7.7]; b = ax.bar(["1", "2", "3", "4"], v, yerr=e, color=[LIGHT, RED, RED, RED], width=0.6, capsize=2, error_kw=dict(lw=0.9))
    for i, (a, s) in enumerate(zip(v, e)):
        ax.text(i, a + s + 3, f"{a:.0f}", ha="center", fontsize=FS + 1, fontweight="bold")
    ax.set(ylim=(0, 98), xlabel="number of levels", ylabel="success (%)"); clean(ax); save(fig, "l51_depth.pdf", log)


def rotated():
    """Synthetic: a grid of true states, a nonlinear scramble (what the camera sees), and the truth up to a rotation (what the theorem promises)."""
    r = np.random.default_rng(SEED); z = r.normal(size=(900, 2)); c = np.arctan2(z[:, 1], z[:, 0]); a = 1.1 * np.hypot(*z.T); s = np.c_[z[:, 0] * np.cos(a) - z[:, 1] * np.sin(a), z[:, 0] * np.sin(a) + z[:, 1] * np.cos(a)]; s = np.c_[s[:, 0] + 0.35 * s[:, 1] ** 2, s[:, 1]]
    q = 0.9; R = np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]); fig, axes = plt.subplots(1, 3, figsize=(W, 1.75)); fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.02, wspace=0.06)
    for ax, p, t, col in ((axes[0], z, "the true state", BLUE), (axes[1], s, "what the pictures do to it", INK), (axes[2], z @ R.T, "learned: the truth, turned", GREEN)):
        ax.scatter(*p.T, c=c, cmap="twilight", s=5, lw=0); ax.set_title(t, fontsize=FS, color=col); ax.set(xlim=(-3.4, 3.4), ylim=(-3.1, 3.1), xticks=[], yticks=[])
    save(fig, "l51_rotated.pdf", log)


def words():
    """Made-up 2-number embeddings: the average of two fitting words lies on a word that does not fit."""
    w = {"hot": (3.0, 1.0), "cold": (-3.0, 1.0), "lukewarm": (0.1, 0.85), "broken": (0.6, -1.3)}; m = (np.array(w["hot"]) + w["cold"]) / 2; check("average", m.tolist(), [0.0, 1.0])
    fig, ax = plt.subplots(figsize=(3.3, 1.7)); fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    for n, p in w.items():
        ok = n in ("hot", "cold"); ax.plot(*p, "o", color=BLUE if ok else GREY, ms=6); ax.text(p[0], p[1] - 0.5, n, ha="center", fontsize=FS, color=BLUE if ok else GREY)
    ax.plot(*m, "X", color=RED, ms=9); ax.text(m[0], m[1] + 0.42, "best guess: the average", ha="center", fontsize=FS, color=RED, fontweight="bold")
    for n in ("hot", "cold"):
        ax.plot([w[n][0], m[0]], [w[n][1], m[1]], color=RED, ls=":", lw=1)
    ax.set(xlim=(-4.2, 4.2), ylim=(-2.2, 2.2), xticks=[], yticks=[]); save(fig, "l51_words.pdf", log)


def anchors():
    check("pixels", 224 * 224 * 3, 150528); check("smaller", round(150528 / 192), 784); check("speed", round(47 / 0.98), 48); check("PLDM search", 10 ** 6, 1000000)
    check("moving pixels PushT", round(224 * 224 * 0.0064), 321); check("moving pixels SLIM", round(224 * 224 * 0.0037), 186); check("SLIM", round(3 / 1200, 4), 0.0025)
    check("halving", [round(1 / 2 ** k, 3) for k in range(1, 5)], [0.5, 0.25, 0.125, 0.062])


if __name__ == "__main__":
    for draw in (one_recipe, worlds, pipeline, shadow_by_hand, clouds, horizon, depth, rotated, words, anchors):
        if len(sys.argv) == 1 or draw.__name__ in sys.argv[1:]:
            draw()
