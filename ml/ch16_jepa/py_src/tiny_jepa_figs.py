"""Figures of deck L39 that show the practical's saved run, and the numbers its slides print.

Reads results/tiny_jepa.json (written by xx_tiny_jepa_collapse_solution.ipynb), trains nothing.
Writes fig/l39_toy_world.pdf, l39_collapse.pdf, l39_leaves.pdf, l39_protect.pdf and results/tiny_jepa_numbers.tex.
Run (about 10 s):  ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/tiny_jepa_figs.py
"""
import numpy as np

from jepa_common import BLUE, FS, FS_S, GREY, INK, LIGHT, RED, RESULTS, clean, load_json, plt, save, setup_logging

log = setup_logging("tiny_jepa_figs")
W = 5.5
r = load_json("tiny_jepa.json")


def toy_world():
    fig, axes = plt.subplots(2, 4, figsize=(W, 1.5))
    fig.subplots_adjust(left=0.105, right=0.995, top=0.88, bottom=0.02, wspace=0.06, hspace=0.08)
    for i in range(4):
        for row in range(2):
            axes[row, i].imshow(np.array(r["world"]["example_frames"][i][row]), cmap="Greys", vmin=-0.9, vmax=1.3)
            axes[row, i].set(xticks=[], yticks=[])
    for i in range(4):
        axes[0, i].text(3.5, -1.0, "digit", ha="center", va="bottom", fontsize=FS_S, color=INK); axes[0, i].text(11.5, -1.0, "leaves", ha="center", va="bottom", fontsize=FS_S, color=GREY)
    for row, name in enumerate(("frame 1", "frame 2")):
        axes[row, 0].set_ylabel(name, fontsize=FS, rotation=0, ha="right", va="center", color=BLUE)
    save(fig, "l39_toy_world.pdf", log)


def collapse():
    none = r["collapse"]["none"]; e = np.arange(1, len(none["loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.75)); fig.subplots_adjust(left=0.075, right=0.99, top=0.87, bottom=0.21, wspace=0.42)
    for ax, key, title, col in ((axes[0], "loss", "the loss: wonderful", INK), (axes[1], "spread", "the spread: gone", RED), (axes[2], "accuracy", "digit read by the probe", RED)):
        ax.plot(e, np.array(none[key]) * (100 if key == "accuracy" else 1), color=col, lw=1.8); ax.set_title(title, fontsize=FS, color=col); ax.set_xlabel("epoch"); clean(ax)
    axes[0].set_yscale("log"); axes[1].set_ylim(0, None); axes[2].set_ylim(0, 100)
    axes[2].axhline(10, color=GREY, ls=":", lw=1); axes[2].text(len(e), 13, "guessing", ha="right", fontsize=FS_S, color=GREY)
    axes[2].yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    save(fig, "l39_collapse.pdf", log)


def leaves():
    b = r["settings"]["brightness"]; t = r["leaves"]["table"]
    fig, ax = plt.subplots(figsize=(3.3, 2.1)); fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.2)
    for name, col, dy in (("jepa", RED, 5), ("pixels", GREY, -11)):
        v = np.array([t[str(x)][name] for x in b]) * 100; m = v.mean(1)
        ax.errorbar(b, m, yerr=[m - v.min(1), v.max(1) - m], color=col, lw=1.8, marker="o", ms=4, capsize=2)
        for x, y in list(zip(b, m))[1:]:
            ax.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 6 if y < 20 else dy), ha="center", fontsize=FS, color=col, fontweight="bold")
    ax.text(0.03, 30, "predicts the representation", color=RED, fontsize=FS); ax.text(0.03, 18, "predicts the pixels", color=GREY, fontsize=FS)
    ax.set(ylim=(0, 105), xticks=b, xlabel="brightness of the leaves", ylabel="digits read (%)"); clean(ax)
    save(fig, "l39_leaves.pdf", log)


def protect():
    names = [("nothing", "nothing"), ("stop_the_gradient", "stop the\ngradient"), ("slow_teacher", "slow\nteacher"), ("ask_for_spread", "ask for\nspread")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.85)); fig.subplots_adjust(left=0.08, right=0.99, top=0.87, bottom=0.24, wspace=0.22)
    cols = [RED, LIGHT, LIGHT, BLUE]
    acc = [100 * r["protect"][k]["mean"] for k, _ in names]; loss = [np.mean(r["protect"][k]["loss_last"]) for k, _ in names]
    b = axes[0].bar([n for _, n in names], loss, color=cols, width=0.62); axes[0].set_yscale("log"); axes[0].set_ylim(min(loss) / 2.5, max(loss) * 5)
    axes[0].bar_label(b, labels=[f"{v:.4f}" for v in loss], padding=2, fontsize=FS_S); axes[0].set_title("last loss (log scale)", fontsize=FS)
    b = axes[1].bar([n for _, n in names], acc, color=cols, width=0.62); axes[1].set_ylim(0, 112)
    axes[1].bar_label(b, labels=[f"{v:.0f}%" for v in acc], padding=5, fontsize=FS, fontweight="bold"); axes[1].set_title("digits read by the probe", fontsize=FS)
    for i, (k, _) in enumerate(names):
        v = 100 * np.array(r["protect"][k]["accuracy"]); axes[1].plot([i, i], [v.min(), v.max()], color=INK, lw=1)
    for a in axes:
        clean(a)
    save(fig, "l39_protect.pdf", log)


def numbers():
    c = r["collapse"]; two = float(f"{c['loss_drop']:.1g}") if c["loss_drop"] >= 1000 else round(c["loss_drop"], -1)
    lines = {"tjLossDrop": f"{two:,.0f}".replace(",", "{,}"), "tjNoneAcc": f"{100 * c['none_accuracy']:.0f}", "tjBestAcc": f"{100 * c['spread']['accuracy'][-1]:.0f}",
             "tjRawAcc": f"{100 * r['world']['raw_accuracy']:.0f}", "tjUntrained": f"{100 * r['world']['untrained_accuracy']:.0f}", "tjEpochs": str(r["settings"]["epochs"])}
    text = "% Written by py_src/tiny_jepa_figs.py from results/tiny_jepa.json. Do not edit.\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in lines.items())
    (RESULTS / "tiny_jepa_numbers.tex").write_text(text, encoding="utf-8"); log.info(f"numbers: {lines}")


if __name__ == "__main__":
    toy_world(); collapse(); leaves(); protect(); numbers()
