"""Figures of deck L40 that show the tiny world model practical's saved run, and the numbers its slides print.

Reads results/tiny_world_model.json (written by xx_tiny_world_model_solution.ipynb), trains nothing.
Writes fig/twm_world.pdf, twm_drift.pdf, twm_cem.pdf (5.5 in wide), twm_success.pdf (2.86 in), twm_horizon.pdf (2.53 in),
results/tiny_world_model_numbers.tex (one macro per number) and results/tiny_world_model_text.tex (a suggested text for each figure,
with \\providecommand, so that a deck can use its own).
Run (about 10 s):  ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/twm_figs.py
"""
import time

import numpy as np
from matplotlib.patches import Circle

from jepa_common import BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, RESULTS, T_BLUE, T_ORANGE, clean, load_json, plt, save, setup_logging

log = setup_logging("twm_figs")
W = 5.5
r = load_json("tiny_world_model.json")
PUSHER, BLOCK = r["world"]["pusher_radius"], r["world"]["block_radius"]


def table(ax):
    """The table from above. y grows downwards, as in the photos."""
    ax.set(xlim=(0, 1), ylim=(1, 0), xticks=[], yticks=[], aspect="equal")
    for side in ax.spines.values():
        side.set(color=GREY, linewidth=0.8)


def disc(ax, centre, radius, ec, fc="none", ls="-", lw=1.2, z=2, alpha=1.0):
    ax.add_patch(Circle(centre, radius, facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=z, alpha=alpha))


def world():
    w = r["world"]
    before, after = np.array(w["example_positions"])
    move = np.array(w["example_action"])
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.72))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.8, bottom=0.115, wspace=0.07)
    for ax, state in zip(axes[:2], (before, after)):
        table(ax)
        disc(ax, state[2:], BLOCK, BLUE, T_BLUE)
        disc(ax, state[:2], PUSHER, INK, "#DDDDDD")
    axes[0].text(before[2], before[3], "block", ha="center", va="center", fontsize=FS_S, color=BLUE)
    axes[0].text(before[0], before[1] + 0.17, "pusher", ha="center", va="center", fontsize=FS_S, color=INK)
    tip = before[:2] + move * 1.6
    axes[0].annotate("", xy=tip, xytext=before[:2], arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2, shrinkA=0, shrinkB=0), zorder=5)
    axes[0].text(before[0] - 0.1, before[1] - 0.16, "action", ha="center", va="center", fontsize=FS, color="#B87F00", fontweight="bold")
    # the block's old place, and how far it went
    disc(axes[1], before[2:], BLOCK, LIGHT, ls="--", lw=0.9, z=1)
    way = np.linalg.norm(after[2:] - before[2:])
    axes[1].text(after[2], after[3] - 0.2, f"pushed by {way:.2f}", ha="center", va="center", fontsize=FS_S, color=BLUE)
    for ax, picture in zip(axes[2:], w["example_photos"]):
        ax.imshow(np.array(picture, dtype=np.uint8), interpolation="nearest")
        ax.set(xticks=[], yticks=[])
    for ax, title in zip(axes, ("now", "one move later", "photo now", "photo later")):
        ax.set_title(title, fontsize=FS, color=INK, pad=3)
    fig.text(0.247, 0.02, "the real table: 4 numbers, for the referee", ha="center", fontsize=FS_S, color=GREY)
    fig.text(0.753, 0.02, "what the model gets: 24 x 24 pixels and the action", ha="center", fontsize=FS_S, color=GREY)
    save(fig, "twm_world.pdf", log)


def drift():
    d = r["drift"]
    real, imagined = np.array(d["example_real"]), np.array(d["example_imagined"])
    fig = plt.figure(figsize=(W, 2.15))
    left = fig.add_axes([0.005, 0.03, 0.365, 0.86])
    table(left)
    left.set_title("one table, 20 moves", fontsize=FS, pad=3)
    disc(left, real[0, 2:], BLOCK, LIGHT, "#EEEEEE", z=1)
    disc(left, real[-1, 2:], BLOCK, BLUE, lw=1.0)
    disc(left, imagined[-1, 2:], BLOCK, RED, ls="--", lw=1.0)
    for path, colour, ls in ((real, BLUE, "-"), (imagined, RED, "--")):
        left.plot(path[:, 2], path[:, 3], color=colour, ls=ls, lw=1.6, marker="o", ms=2.2, zorder=4)
        left.plot(path[:, 0], path[:, 1], color=colour, ls=ls, lw=0.7, alpha=0.45, zorder=3)
    left.text(0.03, 0.955, "thick: the block, thin: the pusher", fontsize=FS_S, color=GREY)
    left.text(0.03, 0.88, "real", fontsize=FS_S, color=BLUE, fontweight="bold")
    left.text(0.17, 0.88, "imagined", fontsize=FS_S, color=RED, fontweight="bold")
    ax = fig.add_axes([0.475, 0.19, 0.515, 0.7])
    moves = np.arange(1, 21)
    curves = d["curves"]["block"]
    for name, colour, ls in (("nothing moves", GREY, "--"), ("looks every time", BLUE, "-"), ("imagined", RED, "-")):
        ax.plot(moves, curves[name], color=colour, ls=ls, lw=1.8)
    top = max(curves["nothing moves"][-1], curves["imagined"][-1])
    ax.set(xlim=(1, 20), ylim=(0, top * 1.12), xticks=[1, 5, 10, 15, 20], xlabel="moves ahead")
    ax.set_title("how far off is the block? (the table is 1 wide)", fontsize=FS, pad=3)
    ax.text(10.6, curves["nothing moves"][9] + 0.045 * top, "says 'nothing moves'", ha="right", fontsize=FS_S, color=GREY)
    ax.text(16.6, curves["imagined"][16] + 0.045 * top, "imagined", ha="right", fontsize=FS_S, color=RED)
    ax.text(19.8, curves["looks every time"][14] - 0.075 * top, "looks at every photo", ha="right", va="center", fontsize=FS_S, color=BLUE)
    for name, colour in (("nothing moves", GREY), ("imagined", RED), ("looks every time", BLUE)):
        ax.annotate(f"{curves[name][-1]:.2f}", (20, curves[name][-1]), textcoords="offset points", xytext=(-2, 4), ha="right", fontsize=FS, color=colour,
                    fontweight="bold")
    clean(ax)
    save(fig, "twm_drift.pdf", log)


def cem():
    c = r["cem"]
    fig = plt.figure(figsize=(W, 1.62))
    side = 0.24
    for column, title in enumerate(("round 1", "round 2", "round 4", "what it then did")):
        ax = fig.add_axes([0.004 + column * (side + 0.0107), 0.02, side, 0.82])
        table(ax)
        ax.set_title(title, fontsize=FS, pad=3, color=INK if column < 3 else BLUE)
        disc(ax, c["block"], BLOCK, BLUE, T_BLUE, z=1)
        disc(ax, c["pusher"], PUSHER, INK, "#DDDDDD", z=1)
        disc(ax, c["goal_block"], BLOCK, GREEN, ls="--", lw=1.6, z=6)
        if column == 3:                                     # the real table, a new plan every 2 moves
            path = np.array(c["solved_path"])
            ax.plot(path[:, 0], path[:, 1], color=BLUE, lw=1.0, marker="o", ms=1.8, zorder=4)
            ax.plot(path[:, 2], path[:, 3], color=BLUE, lw=2.2, zorder=5)
            disc(ax, path[-1, 2:], BLOCK, BLUE, lw=1.0, z=5)
            disc(ax, path[-1, :2], PUSHER, INK, lw=0.8, z=5)
            continue
        page = c["rounds"][(0, 1, 3)[column]]
        ways, elite = np.array(page["ways"]), set(page["elite"])
        for i in sorted(range(len(ways)), key=lambda i: i in elite):
            path = np.vstack([c["pusher"], ways[i, :, :2]])
            chosen = i in elite
            ax.plot(path[:, 0], path[:, 1], color=RED if chosen else GREY, lw=0.9 if chosen else 0.5, alpha=1 if chosen else 0.3, zorder=4 if chosen else 3)
    save(fig, "twm_cem.pdf", log)


def success():
    s = r["success"]
    rows = [("dice", s["push"]["dice"], GREY), ("our\nmodel", s["push"]["model"], RED), ("perfect\nimagination", s["push"]["perfect"], BLUE)]
    fig, ax = plt.subplots(figsize=(0.52 * W, 2.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.2)
    for x, (name, score, colour) in enumerate(rows):
        share = 100 * score["share"]
        ax.bar(x, share, width=0.6, color=colour)
        ax.errorbar(x, share, yerr=[[share - 100 * score["low"]], [100 * score["high"] - share]], color=INK, lw=1, capsize=3)
        ax.text(x, 100 * score["high"] + 3, f"{share:.0f}%", ha="center", fontsize=FS + 1, fontweight="bold", color=colour)
    ax.set(xlim=(-0.5, 2.5), ylim=(0, 112), yticks=[], xticks=range(3), xticklabels=[name for name, _, _ in rows])
    ax.spines["left"].set_visible(False)
    ax.set_title(f"blocks pushed to the goal, {s['push']['model']['n']} tables", fontsize=FS, pad=3)
    clean(ax)
    save(fig, "twm_success.pdf", log)


def horizon():
    h = r["horizon"]
    fig, ax = plt.subplots(figsize=(0.46 * W, 2.0))
    fig.subplots_adjust(left=0.175, right=0.975, top=0.86, bottom=0.2)
    x = np.arange(len(h["lengths"]))
    for name, colour, shift in (("perfect", BLUE, 0.0), ("model", RED, 0.05)):
        share, low, high = (np.array([100 * p[key] for p in h[name]]) for key in ("share", "low", "high"))
        ax.errorbar(x + shift, share, yerr=[share - low, high - share], color=colour, lw=1.7, marker="o", ms=3, elinewidth=0.6, capsize=1.5)
        blind = [100 * p["share"] for p in h[f"{name}_blind" if name == "perfect" else "blind"]]
        ax.plot(x, blind, color=colour, lw=1.4, ls=":", marker="o", ms=2.5, mfc="white")
        ax.text(4.12, blind[-1] - 1, "blind", ha="left", va="center", fontsize=FS_S, color=colour)
        ax.text(4.12, share[-1] - 1, {"perfect": "perfect", "model": "model"}[name], ha="left", va="center", fontsize=FS_S, color=colour, fontweight="bold")
    ax.set(xticks=x, xticklabels=h["lengths"], ylim=(0, 105), yticks=[0, 50, 100], xlabel="moves in a plan", xlim=(-0.25, 5.45))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_title("solved, by length of the plan", fontsize=FS, pad=3)
    clean(ax)
    save(fig, "twm_horizon.pdf", log)


def numbers():
    s, p, d, h = r["success"], r["probe"], r["drift"], r["horizon"]
    percent = lambda score, key="share": f"{100 * score[key]:.0f}"
    lines = {
        "twmPhotoNumbers": "1{,}728", "twmVectorNumbers": str(r["model"]["numbers"]), "twmMoves": f"{r['data']['moves']:,}".replace(",", "{,}"),
        "twmDicePushes": f"{100 * r['play']['dice']:.0f}", "twmCuriousPushes": f"{100 * r['play']['curious']:.0f}",
        **{f"twmProbe{name}{thing.capitalize()}": f"{p[key][thing]:.2f}"
           for name, key in (("Raw", "raw"), ("Untrained", "untrained"), ("First", "first_try"), ("Model", "model")) for thing in ("pusher", "block")},
        "twmDriftOne": f"{d['block_one']:.2f}", "twmDriftTen": f"{d['block_10']:.2f}", "twmDriftTwenty": f"{d['block_20']:.2f}", "twmStillTwenty": f"{d['still_20']:.2f}",
        "twmDriftLast": f"{d['curves']['block']['looks every time'][-1]:.2f}", "twmBeatenUntil": str(d["beaten_until"]),
        "twmReachModel": percent(s["reach"]["model"]), "twmReachDice": percent(s["reach"]["dice"]),
        **{f"twmPush{name}{end}": percent(s["push"][key], field) for name, key in (("Dice", "dice"), ("Model", "model"), ("Perfect", "perfect"))
           for end, field in (("", "share"), ("Low", "low"), ("High", "high"))},
        "twmBlindLong": percent(h["blind"][-1]), "twmLookLong": percent(h["model"][-1]), "twmPerfectLong": percent(h["perfect"][-1]), "twmPerfectShort": percent(h["perfect"][0]),
        "twmBlindEight": percent(h["blind"][2]), "twmPerfectBlindLong": percent(h["perfect_blind"][-1]),
        "twmPhotoRed": percent(r["photos"]["red"]), "twmPhotoCorner": percent(r["photos"]["corner"]), "twmPhotoNoPusher": percent(r["photos"]["no_pusher"]),
        "twmPlanMs": f"{r['runtime']['one_plan_ms']:.0f}",
    }
    text = "% Written by py_src/twm_figs.py from results/tiny_world_model.json. Do not edit.\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in lines.items())
    (RESULTS / "tiny_world_model_numbers.tex").write_text(text, encoding="utf-8")
    log.info(f"numbers: {lines}")


TEXT = r"""% Written by py_src/twm_figs.py. Suggested text for the figures in L40; needs tiny_world_model_numbers.tex and jepa_style.tex.
\providecommand{\twmsrc}{\src{Our toy: measured in the practical, saved run of 30 December 2026.}}
\providecommand{\twmworldtext}{\small
  We move the round \textbf{pusher}. The round \textbf{block} moves only when it is pushed. The model gets \twmMoves{} moves of play without a goal:
  photo, \act{action}, next photo. No positions, no reward.
  \vskip 3pt
  With pure dice the block moves in \twmDicePushes\% of the moves: almost nothing to learn from. So the player walks towards the block half of the time (\twmCuriousPushes\%).
  \twmsrc}
\providecommand{\twmprobetable}{\begin{center}\small
  \begin{tabular}{L{0.52\textwidth}cc}
    \toprule
    $R^2$ of the probe on new tables & \textbf{pusher} & \textbf{block} \\
    \midrule
    all \twmPhotoNumbers{} pixels & \twmProbeRawPusher & \twmProbeRawBlock \\
    \midrule
    \twmVectorNumbers{} numbers of an untrained encoder & \twmProbeUntrainedPusher & \twmProbeUntrainedBlock \\
    \midrule
    \twmVectorNumbers{} numbers: prediction error + spread & \textcolor{armred}{\textbf{\twmProbeFirstPusher}} & \twmProbeFirstBlock \\
    \midrule
    \twmVectorNumbers{} numbers: the same + ``which action was it?'' & \textbf{\twmProbeModelPusher} & \textbf{\twmProbeModelBlock} \\
    \bottomrule
  \end{tabular}\end{center}}
\providecommand{\twmdrifttext}{\small
  One photo, then 20 moves in the head. The error of the block grows to \pred{\twmDriftTwenty}. A model that looks at every photo stays at \real{\twmDriftLast}, and most of
  that is the probe's own reading error.
  \vskip 3pt
  Still far better than ``nothing moves'' (\twmStillTwenty), except in the first \twmBeatenUntil{} moves.
  \twmsrc}
\providecommand{\twmcemtext}{\small
  Grey: 100 imagined ways of the pusher. \pred{Red}: the 10 best. The block has to go to the \goal{green circle}, so the pusher must first walk \textbf{around} it. Nobody told it so.
  \twmsrc}
\providecommand{\twmsuccesstext}{\small
  From photos alone, without a reward: \pred{\twmPushModel\%} (95\% interval \twmPushModelLow{} to \twmPushModelHigh). The same search in the real simulator, with the true positions: \real{\twmPushPerfect\%} (\twmPushPerfectLow{} to \twmPushPerfectHigh).
  \vskip 3pt
  Longer plans help the perfect imagination, and hardly the model: the end of its plan is made up. \textbf{Blind} (no new photo until the plan is done), long plans fail for both.
  \twmsrc}
"""


def text():
    (RESULTS / "tiny_world_model_text.tex").write_text(TEXT, encoding="utf-8")


if __name__ == "__main__":
    start = time.perf_counter()
    world(), drift(), cem(), success(), horizon(), numbers(), text()
    log.info(f"done in {time.perf_counter() - start:.0f} s")
