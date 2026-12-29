"""Figures for LLM-14 "Anatomy of a 2026 LLM" (llms/20_anatomy_2026/LLM14_anatomy_2026.tex).

No model runs. The numbers come from published config.json files and papers, read again on 2026-12-29, or from toys;
all of them are computed and asserted in anatomy_numbers.py (its docstring lists every config) and saved to
results/anatomy_figs.json.

Into llms/20_anatomy_2026/fig/:
  anat_phases.pdf      prefill (whole prompt, one pass) and decode (one token per pass, cache read every time)
  anat_phase_time.pdf  what each phase waits for, on a GPU with round numbers
  anat_heads.pdf       which query heads share which key/value head: multi-head, grouped-query, multi-query
  anat_mla.pdf         multi-head latent attention: compress, store, rebuild, with DeepSeek-V3's sizes
  anat_mla_fold.pdf    decoding with MLA: rebuild every old token, or fold the matrix into the one query
  anat_window.pdf      the full and the sliding-window mask, and gpt-oss-20b's alternating layers
  anat_reach.pdf       how far information travels through windowed layers, and what one full layer changes
  anat_state.pdf       a linear-attention state by hand: two facts, just adding a third, the delta rule
  anat_sparse.pdf      sparse attention by hand: index scores, the chosen three, attention over them
  anat_fourways.pdf    four ways to look back: what is stored and what is read
  anat_borrow.pdf      DeepSeek-V4.1-Flash: four layers store for all, and pairs of tokens share an entry
  anat_kv.pdf          growing cache per token of seven models, 2019 to 2026 (log scale)
  anat_moe_layer.pdf   one MLP against a router and 32 experts: which weights two tokens touch
  anat_moe.pdf         stored against used parameters of six mixture-of-experts models (log scale)
  anat_touch.pdf       share of the experts a batch of tokens touches, if tokens chose at random
  anat_flash.pdf       attention with the whole score matrix in main memory, and tile by tile
  anat_mtp.pdf         multi-token prediction: the extra block that guesses the token after next
  anat_chain.pdf       one drafting block run three times, each guess fed into the next
  anat_gpu.pdf         weights and caches on an 80 GB GPU: how many users fit
  anat_batch.pdf       static against continuous batching over time (toy)
  anat_pages.pdf       reserved blocks against pages (toy)
  anat_prefix.pdf      two requests with the same beginning share its pages
  anat_stack.pdf       GPT-2, gpt-oss-20b and Qwen4-35B-A3B layer by layer

Run (repo root, ~40 s):  ./ma/.venv/Scripts/python.exe llms/20_anatomy_2026/py_src/anatomy_figs.py
"""
import json
import time

import numpy as np
from matplotlib.patches import Polygon

import anatomy_numbers as num
from anatomy_common import (BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, RESULTS, T_BLUE, T_GREEN, T_GREY,
                            T_ORANGE, T_RED, arrow, box, canvas, check, clean, matrix, plt, rect, save, setup_logging)

W = 5.3                    # inches: the text width of a 16:9 slide


def cells(ax, x, y, n, s, fc, ec="white", lw=0.8, h=None):
    """A row of n squares starting at (x, y); fc is one colour or a list."""
    for i in range(n):
        rect(ax, x + i * s, y, s, h or s, fc[i] if isinstance(fc, list) else fc, ec, lw)


def note(ax, x, y, s, color=GREY, fs=FS_S, ha="center", **kw):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color, **kw)


# ---------------------------------------------------------------- two phases
def fig_phases(log):
    fig, ax = canvas(W, 1.95)
    s = 0.17
    note(ax, 1.0, 1.84, "prefill: one pass", BLUE, FS, fontweight="bold")
    cells(ax, 0.32, 1.48, 8, s, BLUE)
    note(ax, 1.0, 1.4, "the whole prompt, together", INK, FS_S - 0.3)
    arrow(ax, (1.0, 1.32), (1.0, 1.17))
    box(ax, 0.32, 0.83, 8 * s, 0.33, "all layers", fc=T_GREY)
    arrow(ax, (0.8, 0.83), (0.8, 0.63))
    arrow(ax, (1.6, 0.83), (1.83, 0.63), GREEN)
    cells(ax, 0.32, 0.43, 8, s, ORANGE)
    rect(ax, 1.78, 0.43, s, s, GREEN, "white")
    note(ax, 0.98, 0.33, "cache: 8 tokens", "#8A6000", FS_S - 0.3)
    note(ax, 1.87, 0.33, "token 1", GREEN, FS_S - 0.3)
    ax.plot([2.27, 2.27], [0.12, 1.9], color=LIGHT, lw=0.8, ls=":")
    note(ax, 3.8, 1.84, "decode: one pass per token", BLUE, FS, fontweight="bold")
    s2 = 0.082
    for k in range(3):
        x = 2.42 + k * 0.99
        n = 8 + k
        rect(ax, x + 0.36, 1.48, s, s, GREEN, "white")
        note(ax, x + 0.44, 1.4, f"token {k + 1}", GREEN, FS_S - 0.3)
        arrow(ax, (x + 0.44, 1.32), (x + 0.44, 1.17))
        box(ax, x, 0.83, 0.88, 0.33, "all layers", fc=T_GREY)
        arrow(ax, (x + 0.25, 0.63), (x + 0.25, 0.83), "#8A6000")
        arrow(ax, (x + 0.72, 0.83), (x + 0.72, 0.7), GREEN, ms=6)
        cells(ax, x, 0.46, n, s2, ORANGE, lw=0.5, h=0.15)
        note(ax, x + 0.44, 0.33, f"reads {n}", "#8A6000", FS_S - 0.3)
        note(ax, x + 0.79, 0.76, f"{k + 2}", GREEN, FS_S - 0.3, ha="left")
    note(ax, 1.0, 0.13, "waits for arithmetic", RED, FS)
    note(ax, 3.8, 0.13, "waits for memory: weights and cache, every pass", RED, FS)
    save(fig, "anat_phases.pdf", log)


def fig_phase_time(log):
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.15))
    rows = [("prefill, 4,096 tokens (seconds)", [0.66, 0.016], ["0.66 s", "0.016 s"]),
            ("decode, one token (milliseconds)", [0.16, 16.5], ["0.16 ms", "16.5 ms"])]
    for ax, (title, v, lab) in zip(axs, rows):
        b = ax.barh([1, 0], v, 0.62, color=[BLUE, ORANGE])
        ax.bar_label(b, labels=lab, fontsize=FS_S, padding=2)
        ax.set_yticks([1, 0], ["arithmetic", "reading memory"])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, max(v) * 1.3)
        ax.set_xticks([])
        ax.set_title(title, fontsize=FS_S)
        clean(ax)
        ax.spines["bottom"].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, "anat_phase_time.pdf", log)


# ---------------------------------------------------------------- fewer heads
def fig_heads(log):
    fig, ax = canvas(W, 1.75)
    for j, (name, g, sub) in enumerate([("multi-head", 8, "8 pairs stored"), ("grouped-query", 2, "2 pairs stored"),
                                        ("multi-query", 1, "1 pair stored")]):
        x0 = 0.12 + j * 1.76
        note(ax, x0 + 0.77, 1.64, name, INK, FS + 0.5, fontweight="bold")
        s, gap = 0.155, 0.04
        qx = [x0 + i * (s + gap) for i in range(8)]
        per = 8 // g
        for i in range(8):
            rect(ax, qx[i], 1.2, s, s, BLUE, "white")
        for k in range(g):
            mid = np.mean([qx[i] + s / 2 for i in range(k * per, (k + 1) * per)])
            for i in range(k * per, (k + 1) * per):
                ax.plot([qx[i] + s / 2, mid], [1.2, 0.72], color=GREY, lw=0.7)
            rect(ax, mid - s / 2, 0.57, s, s, ORANGE, "white")
            rect(ax, mid - s / 2, 0.4, s, s, "#B97900", "white")
        note(ax, x0 + 0.77, 0.2, sub, "#8A6000", FS)
    note(ax, 0.02, 1.45, "query heads", BLUE, FS_S, ha="left")
    note(ax, 0.02, 0.05, "one key head and one value head below each group", GREY, FS_S - 0.3, ha="left")
    save(fig, "anat_heads.pdf", log)


# ---------------------------------------------------------------- MLA
def fig_mla(log):
    fig, ax = canvas(W, 1.95)
    rect(ax, 0.2, 0.42, 0.2, 1.25, T_BLUE, BLUE)
    note(ax, 0.3, 1.8, "token", INK, FS_S)
    note(ax, 0.3, 0.3, "7,168", INK, FS_S)
    arrow(ax, (0.48, 1.05), (1.38, 1.05), BLUE, 1.3)
    note(ax, 0.92, 1.18, "compress", BLUE, FS, fontweight="bold")
    note(ax, 0.92, 0.92, "learned matrix", GREY, FS_S - 0.3)
    rect(ax, 1.62, 0.92, 0.22, 0.32, ORANGE, "#8A6000")
    rect(ax, 1.62, 0.83, 0.22, 0.07, "#B97900", "#8A6000")
    note(ax, 1.73, 1.8, "store", "#8A6000", FS, fontweight="bold")
    note(ax, 1.73, 1.62, "576 numbers", "#8A6000", FS)
    note(ax, 1.73, 1.36, "512: what it says", GREY, FS_S - 0.3)
    note(ax, 1.73, 0.7, "64: where it is", GREY, FS_S - 0.3)
    arrow(ax, (2.0, 1.05), (2.9, 1.05), BLUE, 1.3)
    note(ax, 2.45, 1.18, "rebuild", BLUE, FS, fontweight="bold")
    note(ax, 2.45, 0.92, "learned matrix", GREY, FS_S - 0.3)
    for r in range(8):                      # 128 heads drawn as 8 x 16
        for c in range(16):
            rect(ax, 3.02 + c * 0.066, 0.5 + r * 0.135, 0.058, 0.058, ORANGE, "none", 0)
            rect(ax, 4.17 + c * 0.066, 0.5 + r * 0.135, 0.058, 0.058, "#B97900", "none", 0)
    note(ax, 3.55, 1.8, "128 keys", INK, FS)
    note(ax, 4.7, 1.8, "128 values", INK, FS)
    note(ax, 3.55, 0.3, "192 numbers each", GREY, FS_S)
    note(ax, 4.7, 0.3, "128 numbers each", GREY, FS_S)
    note(ax, 5.22, 0.1, "multi-head would store all of it: 128 x (192 + 128) = 40,960 numbers", RED, FS_S, ha="right")
    save(fig, "anat_mla.pdf", log)


def fig_mla_fold(log):
    fig, ax = canvas(W, 1.6)
    for j, (title, col) in enumerate([("rebuild every old token", RED), ("change the query once", GREEN)]):
        x0 = 0.02 + j * 2.72
        note(ax, x0 + 1.2, 1.5, title, col, FS, fontweight="bold")
        for i in range(4):
            y = 1.12 - i * 0.27
            rect(ax, x0 + 0.1, y, 0.3, 0.16, ORANGE, "#8A6000", 0.6)
            if j == 0:
                box(ax, x0 + 0.62, y - 0.02, 0.5, 0.2, "matrix", fc=T_RED, ec=RED, fs=FS_S - 0.5, r=0.02)
                arrow(ax, (x0 + 0.42, y + 0.08), (x0 + 0.6, y + 0.08), ms=6)
                rect(ax, x0 + 1.3, y, 0.5, 0.16, T_ORANGE, "#8A6000", 0.6)
                arrow(ax, (x0 + 1.13, y + 0.08), (x0 + 1.29, y + 0.08), ms=6)
                arrow(ax, (x0 + 2.14, 0.79), (x0 + 1.83, y + 0.08), BLUE, 0.7, ms=5)
            else:
                arrow(ax, (x0 + 1.06, 0.79), (x0 + 0.43, y + 0.08), BLUE, 0.7, ms=5)
        if j == 0:
            box(ax, x0 + 2.15, 0.68, 0.38, 0.22, "query", fc=T_BLUE, ec=BLUE, fs=FS_S - 0.5, r=0.02)
        else:
            rect(ax, x0 + 1.07, 0.72, 0.3, 0.14, BLUE, BLUE)
            box(ax, x0 + 1.53, 0.69, 0.48, 0.2, "matrix", fc=T_GREEN, ec=GREEN, fs=FS_S - 0.5, r=0.02)
            box(ax, x0 + 2.14, 0.68, 0.38, 0.22, "query", fc=T_BLUE, ec=BLUE, fs=FS_S - 0.5, r=0.02)
            arrow(ax, (x0 + 1.52, 0.79), (x0 + 1.39, 0.79), ms=6)
            arrow(ax, (x0 + 2.13, 0.79), (x0 + 2.02, 0.79), ms=6)
        note(ax, x0 + 0.25, 0.14, "stored", "#8A6000", FS_S)
        note(ax, x0 + 1.55, 0.14, "one product per old token" if j == 0 else "one product, however long the text", col, FS_S)
    ax.plot([2.68, 2.68], [0.05, 1.55], color=LIGHT, lw=0.8, ls=":")
    save(fig, "anat_mla_fold.pdf", log)


# ---------------------------------------------------------------- windows
def fig_window(log):
    fig, ax = canvas(W, 1.9)
    n, s = 8, 0.165
    for j, (title, w) in enumerate([("full layer", n), ("window of 3", 3)]):
        x0 = 0.32 + j * 1.75
        note(ax, x0 + n * s / 2, 1.78, title, INK, FS, fontweight="bold")
        for r in range(n):
            for c in range(n):
                on = c <= r and r - c < w
                rect(ax, x0 + c * s, 1.65 - (r + 1) * s, s, s, BLUE if on else ("white" if c > r else T_GREY), LIGHT, 0.5)
        note(ax, x0 + n * s / 2, 0.24, "36 scores" if j == 0 else "21 scores", BLUE, FS)
        check(f"scores, {title}", sum(1 for r in range(n) for c in range(n) if c <= r and r - c < w), 36 if j == 0 else 21)
    note(ax, 0.2, 0.99, "each row: one token", GREY, FS_S - 0.3, rotation=90)
    note(ax, 1.86, 0.07, "columns: the tokens it can read", GREY, FS_S - 0.3)
    x0 = 3.78
    note(ax, x0 + 0.62, 1.78, "gpt-oss-20b", INK, FS, fontweight="bold")
    for i in range(24):
        y = 0.35 + i * 0.054
        rect(ax, x0, y, 0.5, 0.047, T_BLUE if i % 2 == 0 else BLUE, "none", 0)
    note(ax, x0 + 0.58, 0.38, "layer 1: last 128", GREY, FS_S - 0.3, ha="left")
    note(ax, x0 + 0.58, 0.55, "layer 2: all", BLUE, FS_S - 0.3, ha="left")
    note(ax, x0 + 0.58, 0.99, "and so on", GREY, FS_S - 0.3, ha="left")
    note(ax, x0 + 0.58, 1.61, "layer 24: all", BLUE, FS_S - 0.3, ha="left")
    note(ax, x0 + 0.62, 0.18, "24 layers", GREY, FS_S)
    save(fig, "anat_window.pdf", log)


def fig_reach(log):
    fig, ax = canvas(W, 1.72)
    n, s, dy = 9, 0.22, 0.34
    for j, title in enumerate(["three windowed layers (window 3)", "the middle layer is full"]):
        x0 = 0.55 + j * 2.5
        note(ax, x0 + n * s / 2, 1.63, title, INK, FS, fontweight="bold")
        reach = [{8}]
        for lay in range(3):
            w = 3 if not (j == 1 and lay == 1) else n
            reach.append({p for q in reach[-1] for p in range(max(0, q - w + 1), q + 1)})
        for lev, on in enumerate(reach):                 # lev 0 = top layer's output
            y = 1.27 - lev * dy
            for c in range(n):
                rect(ax, x0 + c * s, y, s * 0.86, s * 0.86, (BLUE if lev < 3 else ORANGE) if c in on else "white", LIGHT, 0.6)
            if lev < 3:
                nxt = reach[lev + 1]
                for q in (min(on), max(on)):
                    lo = max(0, q - ((3 if not (j == 1 and lev == 1) else n) - 1))
                    ax.plot([x0 + (q + 0.43) * s, x0 + (lo + 0.43) * s], [y, y - dy + s * 0.86], color=GREY, lw=0.7)
                    ax.plot([x0 + (q + 0.43) * s, x0 + (q + 0.43) * s], [y, y - dy + s * 0.86], color=GREY, lw=0.7)
                check("cone is one piece", len(nxt), max(nxt) - min(nxt) + 1)
            if j == 0:
                note(ax, x0 - 0.07, y + 0.1, ["layer 3", "layer 2", "layer 1", "tokens"][lev], GREY, FS_S - 0.3, ha="right")
        far = 8 - min(reach[3])
        check(f"reach, panel {j}", far, 6 if j == 0 else 8)
        note(ax, x0 + n * s / 2, 0.1, "reaches 2 + 2 + 2 = 6 tokens back" if j == 0 else "reaches every earlier token", "#8A6000", FS)
    save(fig, "anat_reach.pdf", log)


# ---------------------------------------------------------------- a fixed-size state
def fig_state(log):
    fig, ax = canvas(W, 1.7)
    items = [("after two facts", [[2, 0], [1, 3]], T_BLUE, BLUE, "Ani: (2, 1) Gyumri", INK),
             ("Ani moves: just add", [[7, 0], [1, 3]], T_RED, RED, "Ani: (7, 1) no such city", RED),
             ("Ani moves: delta rule", [[5, 0], [0, 3]], T_GREEN, GREEN, "Ani: (5, 0) Yerevan", GREEN)]
    for j, (t, M, fc, ec, res, col) in enumerate(items):
        x0 = 0.35 + j * 1.75
        note(ax, x0 + 0.5, 1.58, t, INK, FS, fontweight="bold")
        note(ax, x0 + 0.25, 1.38, "Ani", GREY, FS_S)
        note(ax, x0 + 0.77, 1.38, "Aram", GREY, FS_S)
        cols = [[fc, "white"], [fc, "white"]]
        matrix(ax, x0, 1.28, M, 0.5, ec=ec, fs=FS + 1, h=0.34, colors=cols)
        note(ax, x0 + 0.5, 0.4, "read " + res.split(":")[0] + ":", GREY, FS_S)
        note(ax, x0 + 0.5, 0.22, res.split(": ")[1], col, FS, fontweight="bold")
        if j:
            arrow(ax, (x0 - 0.6, 0.94), (x0 - 0.12, 0.94), ec, 1.2)
    save(fig, "anat_state.pdf", log)


# ---------------------------------------------------------------- sparse attention
def fig_sparse(log):
    fig, ax = canvas(W, 2.0)
    words, idx = num.SP_WORDS, num.SP_INDEX
    chosen = sorted(np.argsort(idx)[::-1][:3])
    w = num.softmax(num.SP_CHOSEN_SCORES)
    cw, x0 = 0.44, 0.78
    note(ax, 0.7, 1.72, "index score", GREY, FS_S, ha="right")
    note(ax, 0.7, 1.13, "stored", "#8A6000", FS_S, ha="right")
    note(ax, 0.7, 0.32, "attention", BLUE, FS_S, ha="right")
    for i, (t, v) in enumerate(zip(words, idx)):
        on = i in chosen
        x = x0 + i * cw
        rect(ax, x + 0.1, 1.42, cw - 0.2, 0.16 * v + 0.005, GREEN if on else LIGHT, "none", 0)
        note(ax, x + cw / 2, 1.42 + 0.16 * v + 0.08, f"{v:g}", GREEN if on else GREY, FS_S)
        box(ax, x + 0.02, 1.02, cw - 0.04, 0.26, t, fc=T_ORANGE, ec=GREEN if on else "#D9B65A", fs=FS_S, lw=1.6 if on else 0.6,
            r=0.03)
    for k, i in enumerate(chosen):
        x = x0 + (i + 0.5) * cw
        arrow(ax, (x, 1.01), (x, 0.52), GREEN, 1.2)
        rect(ax, x - 0.17, 0.2, 0.34, 0.3, plt.cm.Blues(0.2 + 0.75 * w[k]), BLUE)
        ax.text(x, 0.35, f"{w[k]:.2f}", ha="center", va="center", fontsize=FS_S, color="white" if w[k] > 0.4 else INK)
        check(f"weight of {words[i]}", f"{w[k]:.2f}", ["0.09", "0.24", "0.67"][k])
    note(ax, 4.1, 0.75, "stored, scored cheaply, never read", GREY, FS_S)
    note(ax, 4.1, 0.35, 'question: "What is the door code?"', INK, FS_S)
    save(fig, "anat_sparse.pdf", log)


def fig_fourways(log):
    fig, ax = canvas(W, 1.6)
    n, s, x0 = 16, 0.155, 1.12
    rows = [("full", list(range(n)), list(range(n)), "every token", "every token"),
            ("window", list(range(12, n)), list(range(12, n)), "the last w", "the last w"),
            ("state", [], [], "one fixed table", "one fixed table"),
            ("sparse", list(range(n)), [2, 3, 9, 14], "every token", "the best k")]
    note(ax, x0 + n * s / 2, 1.51, "earlier tokens", GREY, FS_S)
    note(ax, 4.06, 1.51, "stored", "#8A6000", FS, fontweight="bold")
    note(ax, 4.86, 1.51, "read", BLUE, FS, fontweight="bold")
    for j, (name, st, rd, a, b) in enumerate(rows):
        y = 1.17 - j * 0.35
        note(ax, 1.0, y + s / 2, name, INK, FS + 0.5, ha="right", fontweight="bold")
        if name == "state":
            for i in range(n):
                rect(ax, x0 + i * s, y, s, s, "white", LIGHT, 0.5)
            box(ax, x0 + 0.72, y - 0.045, 1.05, 0.25, "one summary", fc=BLUE, ec=BLUE, color="white", fs=FS_S, r=0.03)
        else:
            for i in range(n):
                rect(ax, x0 + i * s, y, s, s, BLUE if i in rd else (T_ORANGE if i in st else "white"), LIGHT, 0.5)
        note(ax, 4.06, y + s / 2, a, "#8A6000", FS_S)
        note(ax, 4.86, y + s / 2, b, BLUE, FS_S)
    save(fig, "anat_fourways.pdf", log)


def fig_borrow(log):
    """DeepSeek-V4.1-Flash: kv_source_layer_ids [2, 8, 14, 20], compress_ratios 0, 0, then 2 (layers 2-19), then 1 (20-39)."""
    fig, ax = canvas(W, 1.75)
    src, s, x0 = [2, 8, 14, 20], 0.123, 0.2
    cols = [(BLUE, T_BLUE), (RED, T_RED), (GREEN, T_GREEN), (ORANGE, T_ORANGE)]
    note(ax, x0, 1.64, "40 layers: 4 store entries, the others use the entries of the last one before them", INK, FS, ha="left",
         fontweight="bold")
    groups = []
    for i in range(40):
        g = max((k for k, q in enumerate(src) if q <= i), default=None)
        groups.append(g)
        fc = "white" if g is None else cols[g][0 if i in src else 1]
        rect(ax, x0 + i * s, 1.2, s, 0.26, fc, LIGHT if g is None else "white", 0.6)
    check("layers per cache", [groups.count(k) for k in (None, 0, 1, 2, 3)], [2, 6, 6, 6, 20])
    for k, q in enumerate(src):
        n = groups.count(k)
        note(ax, x0 + (q + n / 2) * s, 1.09, f"{n} layers", cols[k][0] if k < 3 else "#8A6000", FS_S - 0.3)
    t = 0.25
    for j, (x, lab, m) in enumerate([(0.2, "the first three: one entry for two tokens", 2), (2.72, "the last one: one entry per token", 1)]):
        note(ax, x + 4 * t, 0.85, lab, INK, FS_S + 0.2)
        for i in range(8):
            rect(ax, x + i * t, 0.52, t, 0.2, T_GREY, "white", 0.8)
        for i in range(8 // m):
            rect(ax, x + (i + 0.5) * m * t - 0.09, 0.14, 0.18, 0.18, BLUE if j == 0 else ORANGE, "white", 0.6)
            for r in range(m):
                ax.plot([x + (i * m + r + 0.5) * t, x + (i + 0.5) * m * t], [0.52, 0.32], color=GREY, lw=0.7)
        note(ax, x + 8 * t + 0.06, 0.62, "tokens", GREY, FS_S - 0.3, ha="left")
        note(ax, x + 8 * t + 0.06, 0.23, f"{8 // m} entries", GREY, FS_S - 0.3, ha="left")
    save(fig, "anat_borrow.pdf", log)


def fig_kv(R, log):
    k = R["cache_bytes_per_token"]
    rows = [("GPT-2 small (2019), multi-head", k["gpt2"], "36.9 kB"), ("Falcon-7B (2023), multi-query", k["falcon"], "8.19 kB"),
            ("Llama 3 8B (2024), grouped-query", k["llama"], "131 kB"), ("DeepSeek-V3 (2024), MLA", k["dsv3_mla"], "70.3 kB"),
            ("gpt-oss-20b (2025), half windows", k["gptoss"], "24.6 kB"), ("Qwen4-35B-A3B (2026), 10 of 40 layers", k["qwen4"], "20.5 kB"),
            ("DeepSeek-V4.1-Flash (2026), 16 bits", k["dsv41_16bit"], "2.56 kB"),
            ("the same as stored: 4 bits, index keys", k["dsv41"], "0.89 kB")]
    for name, v, lab in rows:
        check(f"KV chart, {name}", f"{v / 1e3:.3g} kB" if v >= 1e3 else f"{v / 1e3:.2f} kB", lab)
    fig, ax = plt.subplots(figsize=(W, 2.05))
    y = np.arange(len(rows))[::-1]
    b = ax.barh(y, [r[1] for r in rows], 0.66, color=[GREY] + [BLUE] * 6 + [RED])
    ax.bar_label(b, labels=[r[2] for r in rows], fontsize=FS_S, padding=2)
    ax.set_xscale("log")
    ax.set_xlim(300, 6e5)
    ax.set_xticks([1e3, 1e4, 1e5], ["1 kB", "10 kB", "100 kB"])
    ax.minorticks_off()
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("cache that grows, per token (log scale)")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "anat_kv.pdf", log)


# ---------------------------------------------------------------- experts
def fig_moe_layer(log):
    fig, ax = canvas(W, 1.9)
    note(ax, 0.62, 1.78, "one MLP", INK, FS, fontweight="bold")
    rect(ax, 0.17, 0.55, 0.9, 0.9, BLUE, "white")
    note(ax, 0.62, 0.38, "every token uses", GREY, FS_S)
    note(ax, 0.62, 0.23, "every weight", GREY, FS_S)
    ax.plot([1.25, 1.25], [0.1, 1.85], color=LIGHT, lw=0.8, ls=":")
    picks = {0: {3, 9, 14, 29}, 1: {3, 6, 20, 27}}
    for t, (tok, col, tint) in enumerate([('"code"', BLUE, T_BLUE), ('"soup"', RED, T_RED)]):
        x0 = 1.4 + t * 1.98
        note(ax, x0 + 0.95, 1.78, f"32 experts, token {tok}", INK, FS, fontweight="bold")
        box(ax, x0, 0.86, 0.43, 0.3, "router", fc=tint, ec=col, fs=FS_S - 0.3, r=0.03)
        for i in range(32):
            r, c = divmod(i, 8)
            on = i in picks[t]
            x, y = x0 + 0.62 + c * 0.158, 1.24 - r * 0.22
            rect(ax, x, y, 0.135, 0.17, col if on else T_GREY, "white", 0.5)
            if on:
                ax.plot([x0 + 0.44, x], [1.01, y + 0.085], color=col, lw=0.7)
        note(ax, x0 + 1.24, 0.38, "4 used, 28 not touched", col, FS_S)
    note(ax, 3.35, 0.13, "a different choice for every token, in every layer", GREY, FS_S)
    save(fig, "anat_moe_layer.pdf", log)


def fig_moe(log):
    rows = [("Mixtral 8x7B (2023)", 47, 13), ("DeepSeek-V3 (2024)", 671, 37), ("gpt-oss-20b (2025)", 21, 3.6),
            ("Qwen4-35B-A3B (2026)", 35, 3), ("DeepSeek-V4.1-Flash (2026)", 552, 16), ("Kimi K3.1 Pro (2026)", 2800, 104)]
    fig, ax = plt.subplots(figsize=(W, 2.15))
    y = np.arange(len(rows))[::-1]
    b1 = ax.barh(y + 0.19, [r[1] for r in rows], 0.36, color=LIGHT, label="stored")
    b2 = ax.barh(y - 0.19, [r[2] for r in rows], 0.36, color=BLUE, label="used per token")
    ax.bar_label(b1, labels=["2.8T" if r[1] == 2800 else f"{r[1]}B" for r in rows], fontsize=FS_S, padding=2, color=GREY)
    ax.bar_label(b2, labels=[f"{r[2]:g}B  (1 in {int(r[1] / r[2] + 0.5)})" for r in rows], fontsize=FS_S, padding=2)
    ax.set_xscale("log")
    ax.set_xlim(1, 2e4)
    ax.set_xticks([1, 10, 100, 1000], ["1B", "10B", "100B", "1T"])
    ax.minorticks_off()
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("parameters (log scale)")
    ax.legend(frameon=False, fontsize=FS_S, loc="lower right", bbox_to_anchor=(1.0, 0.42), handlelength=1.2)
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "anat_moe.pdf", log)


def fig_touch(R, log):
    t = R["moe"]["touched"]
    fig, ax = plt.subplots(figsize=(2.75, 1.7))
    b = ax.bar(range(len(t)), [100 * v for v in t.values()], 0.68, color=[BLUE] * len(t))
    ax.bar_label(b, labels=["12.5"] + [f"{100 * v:.0f}" for v in list(t.values())[1:]], fontsize=FS_S, padding=1.5)
    ax.set_xticks(range(len(t)), [str(k) for k in t])
    ax.set_xlabel("tokens in the batch")
    ax.set_ylabel("experts read, %")
    ax.set_yticks([0, 50, 100])
    ax.set_ylim(0, 115)
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "anat_touch.pdf", log)


# ---------------------------------------------------------------- FlashAttention
def fig_flash(log):
    fig, ax = canvas(W, 1.95)
    for j, title in enumerate(["the plain way", "FlashAttention"]):
        x0 = 0.1 + j * 2.7
        note(ax, x0 + 1.2, 1.85, title, INK, FS + 0.5, fontweight="bold")
        box(ax, x0, 1.17, 2.42, 0.52, "", fc=T_GREEN, ec=GREEN)
        note(ax, x0 + 0.06, 1.58, "next to one processor: 192 KB", GREEN, FS_S, ha="left")
        box(ax, x0, 0.08, 2.42, 0.82, "", fc=T_GREY, ec=GREY)
        note(ax, x0 + 0.06, 0.79, "main memory: 40 GB", GREY, FS_S, ha="left")
        s = 0.056
        gx, gy = x0 + 1.72, 0.18
        if j == 0:
            for r in range(10):
                for c in range(10):
                    rect(ax, gx + c * s, gy + r * s, s, s, T_RED, RED, 0.3)
            note(ax, x0 + 0.86, 0.5, "all n x n scores", RED, FS)
            note(ax, x0 + 0.86, 0.3, "written, then read back", RED, FS_S)
            for dx, up in ((0.1, False), (0.24, True), (0.38, False)):
                a, b = (gx + dx, 0.92), (gx + dx, 1.17)
                arrow(ax, a if up else b, b if up else a, RED, 1.3, ms=7)
            note(ax, x0 + 1.3, 1.36, "score, softmax, sum", INK, FS_S)
        else:
            for r in range(10):
                for c in range(10):
                    rect(ax, gx + c * s, gy + r * s, s, s, "white", LIGHT, 0.3)
            note(ax, x0 + 0.86, 0.5, "never written", GREEN, FS)
            note(ax, x0 + 0.86, 0.3, "only a running sum per row", GREY, FS_S)
            rect(ax, x0 + 1.78, 1.25, 0.24, 0.24, GREEN, "white")
            note(ax, x0 + 1.0, 1.36, "one tile, start to finish", INK, FS_S)
            ax.add_patch(Polygon([(gx + 2 * s, gy + 10 * s), (gx + 4 * s, gy + 10 * s), (x0 + 2.02, 1.25), (x0 + 1.78, 1.25)],
                                 closed=True, fc=T_GREEN, ec="none", alpha=0.75))
            rect(ax, gx + 2 * s, gy + 8 * s, 2 * s, 2 * s, GREEN, "white", 0.4)
    save(fig, "anat_flash.pdf", log)


# ---------------------------------------------------------------- multi-token prediction
def fig_mtp(log):
    fig, ax = canvas(W, 1.65)
    box(ax, 0.1, 0.62, 0.85, 0.38, '"... the cat"', fc="white")
    box(ax, 1.3, 0.52, 1.15, 0.58, "main model\n(61 layers)", fc=T_BLUE, ec=BLUE, fs=FS)
    box(ax, 2.98, 1.12, 0.85, 0.36, '"sat"', fc=T_GREEN, ec=GREEN, fs=FS)
    box(ax, 2.98, 0.2, 0.95, 0.5, "one extra\nblock", fc=T_ORANGE, ec=ORANGE, fs=FS)
    box(ax, 4.35, 0.27, 0.85, 0.36, '"on"?', fc="white", ec=GREEN, fs=FS)
    arrow(ax, (0.95, 0.81), (1.29, 0.81))
    arrow(ax, (2.45, 0.92), (2.97, 1.26), GREEN, 1.2)
    arrow(ax, (2.45, 0.7), (2.97, 0.47), ORANGE, 1.2)
    arrow(ax, (3.42, 1.12), (3.42, 0.71), ORANGE, 1.2)
    arrow(ax, (3.93, 0.45), (4.34, 0.45), GREEN, 1.2, ls="--")
    note(ax, 2.6, 0.32, "last vector", GREY, FS_S - 0.3)
    note(ax, 4.55, 1.3, "the next token", GREEN, FS_S)
    note(ax, 4.55, 0.12, "a guess at the one after", GREY, FS_S)
    note(ax, 1.3, 0.12, "the next pass checks the guess", GREY, FS_S)
    save(fig, "anat_mtp.pdf", log)


def fig_chain(log):
    fig, ax = canvas(W, 1.75)
    box(ax, 0.05, 0.72, 0.85, 0.5, "main model", fc=T_BLUE, ec=BLUE)
    words = ["sat", "on", "the", "mat"]
    for k in range(3):
        x = 1.5 + k * 1.3
        box(ax, x, 0.72, 0.72, 0.5, "the same\nblock", fc=T_ORANGE, ec=ORANGE)
        arrow(ax, (0.9 if k == 0 else x - 0.58, 0.97), (x - 0.01, 0.97), "#8A6000", 1.3)
        note(ax, x - (0.3 if k == 0 else 0.42), 1.07, "vector", "#8A6000", FS_S - 0.4)
        box(ax, x + 0.13, 1.42, 0.46, 0.25, words[k], fc=T_GREEN if k == 0 else "white", ec=GREEN, fs=FS_S)
        arrow(ax, (x + 0.36, 1.41), (x + 0.36, 1.23), GREEN, 1.0)
        box(ax, x + 0.13, 0.2, 0.46, 0.25, words[k + 1] + "?", fc="white", ec=GREEN, fs=FS_S)
        arrow(ax, (x + 0.36, 0.71), (x + 0.36, 0.46), GREEN, 1.0, ls="--")
        if k < 2:
            arrow(ax, (x + 0.6, 0.34), (x + 1.42, 1.45), GREEN, 0.8, ls=":", rad=0.0, ms=6)
        note(ax, x + 0.36, 0.09, f"guess {k + 1}", GREY, FS_S - 0.3)
    note(ax, 0.48, 1.54, "sure token:", GREEN, FS_S, ha="center")
    ax.plot([0.85, 1.6], [1.54, 1.54], color=GREEN, lw=0.8)
    save(fig, "anat_chain.pdf", log)


# ---------------------------------------------------------------- serving
def fig_gpu(R, log):
    fig, ax = canvas(W, 1.35)
    total = 80.0
    x0, full = 0.05, 5.2
    sc = full / total
    for j, (name, users, per) in enumerate([("8 key/value heads (as built)", R["serving"]["fit"], 0.536870912),
                                            ("32 key/value heads (multi-head)", R["serving"]["fit_mha"], 4 * 0.536870912)]):
        y = 0.86 - j * 0.6
        rect(ax, x0, y, 16 * sc, 0.26, BLUE, "white")
        note(ax, x0 + 8 * sc, y + 0.13, "weights, 16 GB", "white", FS_S)
        for u in range(users):
            rect(ax, x0 + (16 + u * per) * sc, y, per * sc, 0.26, ORANGE, "white", 0.25 if j == 0 else 0.5)
        rect(ax, x0, y, full, 0.26, "none", GREY, 0.8)
        note(ax, x0, y + 0.36, name, INK, FS_S, ha="left")
        note(ax, x0 + full, y + 0.36, f"{users} users", "#8A6000", FS, ha="right", fontweight="bold")
    note(ax, x0 + full / 2, 0.1, "80 GB of GPU memory; every orange piece is one user's cache at 4,096 tokens", GREY, FS_S)
    save(fig, "anat_gpu.pdf", log)


def fig_batch(R, log):
    sv = R["serving"]
    fig, ax = canvas(W, 2.1)
    col = dict(zip("ABCDEF", [BLUE, RED, ORANGE, GREEN, "#6A3D9A", "#4F6D8A"]))
    x0, u, h = 0.62, 0.345, 0.19
    for j, (name, plan, steps) in enumerate([("static", sv["static"], sv["steps"][0]), ("continuous", sv["cont"], sv["steps"][1])]):
        top = 1.86 - j * 0.96
        note(ax, x0, top + 0.13, f"{name}: {steps} steps", INK, FS, ha="left", fontweight="bold")
        for s in range(3):
            y = top - (s + 1) * (h + 0.02)
            rect(ax, x0, y, steps * u, h, T_GREY, LIGHT, 0.5, hatch="////")
            note(ax, x0 - 0.07, y + h / 2, f"slot {s + 1}", GREY, FS_S, ha="right")
        for s, req, a, b in plan:
            y = top - (s + 1) * (h + 0.02)
            rect(ax, x0 + a * u, y, (b - a) * u, h, col[req], "white", 0.8)
            note(ax, x0 + (a + b) / 2 * u, y + h / 2, req, "white", FS_S, fontweight="bold")
        note(ax, x0 + 13 * u, top + 0.13, "24 of 39 places used, 62%" if j == 0 else "24 of 27 places used, 89%",
             RED if j == 0 else GREEN, FS, ha="right")
    arrow(ax, (x0, 0.13), (x0 + 13 * u, 0.13), GREY)
    note(ax, x0 + 6.5 * u, 0.05, "time: one step = one token for every running request", GREY, FS_S - 0.3)
    save(fig, "anat_batch.pdf", log)


def fig_pages(R, log):
    used = R["serving"]["used"]
    fig, ax = canvas(W, 1.75)
    s, x0 = 0.0975, 0.5
    col = [BLUE, RED, ORANGE]
    note(ax, x0, 1.64, "one block per request, sized for the longest answer", INK, FS, ha="left", fontweight="bold")
    for r, n in enumerate(used):
        for i in range(16):
            rect(ax, x0 + (r * 16 + i) * s, 1.2, s, 0.26, col[r] if i < n else T_GREY, "white", 0.4)
        rect(ax, x0 + r * 16 * s, 1.2, 16 * s, 0.26, "none", col[r], 1.2)
        note(ax, x0 + (r * 16 + 8) * s, 1.08, f"request {'ABC'[r]}: {n} of 16", col[r] if r < 2 else "#8A6000", FS_S)
    note(ax, x0, 0.78, "pages of 4 tokens, handed out when needed", INK, FS, ha="left", fontweight="bold")
    page = {0: (0, 4), 1: (1, 4), 2: (0, 1), 4: (2, 3), 5: (1, 4), 7: (1, 1)}        # page -> request, tokens in it
    check("page picture holds the toy", [sum(k for r, k in page.values() if r == q) for q in range(3)], used)
    for p in range(12):
        for i in range(4):
            on = p in page and i < page[p][1]
            rect(ax, x0 + (p * 4 + i) * s, 0.34, s, 0.26, col[page[p][0]] if on else ("white" if p not in page else T_GREY),
                 "white", 0.4)
        rect(ax, x0 + p * 4 * s, 0.34, 4 * s, 0.26, "none", col[page[p][0]] if p in page else LIGHT, 1.0)
        note(ax, x0 + (p * 4 + 2) * s, 0.22, "ABC"[page[p][0]] if p in page else "free",
             GREY if p not in page else (col[page[p][0]] if page[p][0] < 2 else "#8A6000"), FS_S)
    save(fig, "anat_pages.pdf", log)


def fig_prefix(log):
    fig, ax = canvas(W, 1.06)
    pw, ph = 0.5, 0.26
    for i in range(4):
        box(ax, 1.55 + i * (pw + 0.05), 0.42, pw, ph, f"page {i + 1}", fc=T_ORANGE, ec=ORANGE, fs=FS_S - 0.3, r=0.02)
    note(ax, 2.63, 0.27, "instructions and documents: stored once", "#8A6000", FS_S)
    for y, name, col, tint in ([(0.76, "request A", BLUE, T_BLUE), (0.04, "request B", RED, T_RED)]):
        box(ax, 0.05, y, 0.8, 0.26, name, fc=tint, ec=col, fs=FS_S)
        ax.plot([0.85, 1.15], [y + 0.13, y + 0.13], color=col, lw=1.1)
        arrow(ax, (1.15, y + 0.13), (1.52, 0.55), col, 1.1)
        box(ax, 4.12, y, 1.1, 0.26, "its own question", fc=tint, ec=col, fs=FS_S - 0.3)
        arrow(ax, (3.75, 0.55), (4.11, y + 0.13), col, 1.1)
    save(fig, "anat_prefix.pdf", log)


# ---------------------------------------------------------------- three models, layer by layer
def fig_stack(log):
    fig, ax = canvas(W, 1.8)
    FULL, WIN, LINC, SPARSE = BLUE, "#9DB3E0", ORANGE, GREEN
    models = [("GPT-2 small (2019)", [FULL] * 12, "MLP in every layer"),
              ("gpt-oss-20b (2025)", [WIN, FULL] * 12, "32 experts in every layer, 4 used"),
              ("Qwen4-35B-A3B (2026)", [LINC, LINC, LINC, SPARSE] * 10, "256 experts in every layer, 8 used + 1 shared")]
    s = 0.095
    for j, (name, lay, ff) in enumerate(models):
        y = 1.36 - j * 0.46
        note(ax, 1.38, y + 0.1, name, INK, FS_S + 0.2, ha="right", fontweight="bold")
        for i, c in enumerate(lay):
            rect(ax, 1.45 + i * s, y, s, 0.2, c, "white", 0.5)
        note(ax, 1.45, y - 0.09, ff, GREY, FS_S - 0.3, ha="left")
        check(f"{name}: layers", len(lay), [12, 24, 40][j])
    for k, (c, t) in enumerate([(FULL, "all tokens"), (WIN, "last 128"), (LINC, "fixed state"), (SPARSE, "best 2,048")]):
        x = 0.75 + k * 1.12
        rect(ax, x, 0.05, 0.13, 0.13, c, "white")
        note(ax, x + 0.19, 0.115, t, INK, FS_S, ha="left")
    note(ax, 1.45 + 12 * s + 0.12, 1.46, "each cell: one layer's attention", GREY, FS_S, ha="left")
    save(fig, "anat_stack.pdf", log)


def main():
    log = setup_logging("anatomy_figs")
    t0 = time.time()
    R = num.everything()
    fig_phases(log)
    fig_phase_time(log)
    fig_heads(log)
    fig_mla(log)
    fig_mla_fold(log)
    fig_window(log)
    fig_reach(log)
    fig_state(log)
    fig_sparse(log)
    fig_fourways(log)
    fig_borrow(log)
    fig_kv(R, log)
    fig_moe_layer(log)
    fig_moe(log)
    fig_touch(R, log)
    fig_flash(log)
    fig_mtp(log)
    fig_chain(log)
    fig_gpu(R, log)
    fig_batch(R, log)
    fig_pages(R, log)
    fig_prefix(log)
    fig_stack(log)
    RESULTS.mkdir(exist_ok=True)
    R["read_on"] = "2026-12-29"
    (RESULTS / "anatomy_figs.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    log.info(f"23 figures, done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
