"""Figures for LLM-13 "Fine-tuning on a budget: LoRA and QLoRA", part 1: the decision, the memory bill, LoRA step by
step, why a low rank can be enough, merging and serving, QLoRA. Part 2 (data, failures, costs) is
lora_practice_figs.py; the two measurements are lora_gpt2_demo.py and lora_lowrank_exp.py.

Every number a slide prints is asserted here with check(). Sources of the published numbers are next to them.

Into llms/19_lora/fig/:
  lora_job.pdf            three Latin-typed messages and the same messages in Armenian script (illustrative)
  lora_tar.pdf            one typed word, four spellings: tar
  lora_levers.pdf         where a prompt, a retrieved text and a fine-tune enter the model
  lora_decision.pdf       the four questions before any training run
  lora_knowledge.pdf      new facts: fine-tuning against retrieval (Ovadia et al., 2023, Table 2)
  lora_bill.pdf           16 bytes per trained weight, for Llama 3.1 8B (2024)
  lora_sheet.pdf          rank 1: every row is a multiple of one row (toy)
  lora_ayb_rank.pdf       the letter Ayb as a 64 x 64 matrix, rebuilt with rank 1, 2, 4, 8 (SVD)
  lora_forward.pdf        x through W and through B A, with numbers (toy)
  lora_shapes.pdf         one 4,096 x 4,096 matrix of Llama 3.1 8B next to its rank-16 B and A
  lora_alpha.pdf          the size of the update when the rank grows, alpha/r against alpha/sqrt(r) (random matrices)
  lora_layers.pdf         the seven matrices of one Llama block: weights, and what rank 16 adds
  lora_hu_rank.pdf        accuracy against rank on GPT-3 175B (Hu et al., 2021, Table 6)
  lora_lowrank.pdf        measured: the update of a full fine-tune cut to its top r directions
  lora_biderman.pdf       where low ranks fall behind (Biderman et al., 2024)
  lora_capacity.pdf       bits an adapter can hold against bits a dataset carries (rule of thumb, by hand)
  lora_merge.pdf          W + 2 B A = W', with numbers (toy)
  lora_many.pdf           ten tasks: ten full copies against one base and ten adapters
  lora_what4bit.pdf       which parts of Llama 3.1 8B are in 4 bits
  lora_nf4.pdf            real weights of multilingual-e5-small (2023) with NF4's levels and even levels
  lora_flow.pdf           QLoRA: forward through the frozen 4-bit matrix, backward to the adapters
  lora_t4.pdf             the same model on a T4: full, LoRA, QLoRA

Run (repo root, ~40 s):  ./ma/.venv/Scripts/python.exe llms/19_lora/py_src/lora_figs.py
"""
import json
import math
import sys
import time

import numpy as np

from lora_common import (BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, RESULTS, SEED, T_BLUE, T_GREEN, T_GREY,
                         T_ORANGE, T_RED, arrow, box, canvas, check, clean, load_json, matrix, plt, rect, save,
                         setup_logging)

# ---------------------------------------------------------------- Llama 3.1 8B (2024), from its config.json
LL = {"d": 4096, "layers": 32, "mlp": 14336, "kv": 1024, "vocab": 128256}
MODULES = [("q", 4096, 4096), ("k", 4096, 1024), ("v", 4096, 1024), ("o", 4096, 4096),
           ("gate", 4096, 14336), ("up", 4096, 14336), ("down", 14336, 4096)]
T4_GB = 16
BYTES_TRAINED = 16            # LLM-8: 2 weight + 2 gradient + 4 exact copy + 4 + 4 Adam


def llama():
    lin = sum(i * o for _, i, o in MODULES) * LL["layers"]
    emb = 2 * LL["vocab"] * LL["d"]
    norms = (2 * LL["layers"] + 1) * LL["d"]
    lora = {r: sum(r * (i + o) for _, i, o in MODULES) * LL["layers"] for r in (8, 16, 32)}
    return {"linear": lin, "embed_head": emb, "norms": norms, "total": lin + emb + norms, "lora": lora}


def by_hand():
    m = llama()
    check("Llama 3.1 8B parameters", m["total"], 8030261248)          # the safetensors total on Hugging Face
    n = 8e9
    check("bill, GB", [n * b / 1e9 for b in (2, 2, 4, 4, 4)], [16, 16, 32, 32, 32])
    check("bill total, GB", n * BYTES_TRAINED / 1e9, 128)
    check("share only because it is trained", 14 / 16, 0.875)
    check("q matrix", 4096 * 4096, 16777216)
    check("rank-16 pair", 16 * (4096 + 4096), 131072)
    check("rank-16 pair, %", round(100 * 131072 / 16777216, 2), 0.78)
    check("build B A, then multiply", 17 * 16777216, 285212672)
    check("GPT-3 over e5-small", round(175e9 / 117653760, -2), 1500)
    per = {k: 16 * (i + o) for k, i, o in MODULES}
    check("rank 16 per module", per, {"q": 131072, "k": 81920, "v": 81920, "o": 131072, "gate": 294912, "up": 294912,
                                      "down": 294912})
    check("rank 16 per block", sum(per.values()), 1310720)
    check("rank 16, whole model", m["lora"][16], 41943040)
    check("rank 16, % of the model", round(100 * m["lora"][16] / m["total"], 2), 0.52)
    q_v = (per["q"] + per["v"]) * 32
    check("q and v only, rank 16", q_v, 6815744)
    check("mlp share of a block's weights, %", round(100 * 3 * 4096 * 14336 / sum(i * o for _, i, o in MODULES)), 81)
    lora_gb = m["lora"][16] * BYTES_TRAINED / 1e9
    check("adapters while training, GB", round(lora_gb, 2), 0.67)
    check("base in 16 bits, GB", round(m["total"] * 2 / 1e9, 1), 16.1)
    check("LoRA total, GB", round(m["total"] * 2 / 1e9 + lora_gb, 1), 16.7)
    bits_nf4 = 4 + 8 / 64 + 32 / (64 * 256)
    check("double quantization", (32 / 64, round(8 / 64 + 32 / (64 * 256), 3)), (0.5, 0.127))
    check("saved bits", round(0.5 - (8 / 64 + 32 / (64 * 256)), 3), 0.373)
    four = m["linear"] * bits_nf4 / 8 / 1e9
    sixteen = (m["embed_head"] + m["norms"]) * 2 / 1e9
    check("linear weights, billions", round(m["linear"] / 1e9, 2), 6.98)
    check("embedding and head, billions", round(m["embed_head"] / 1e9, 2), 1.05)
    check("4-bit part, GB", round(four, 1), 3.6)
    check("16-bit part, GB", round(sixteen, 1), 2.1)
    check("QLoRA base, GB", round(four + sixteen, 1), 5.7)
    check("QLoRA with adapters, GB", round(four + sixteen + lora_gb, 1), 6.4)
    check("naive 8B x half a byte, GB", 8e9 * 0.5 / 1e9, 4)
    check("double quantization on this model, GB", round(m["linear"] * 0.373 / 8 / 1e9, 1), 0.3)
    check("one copy of the logits, GB", round(1024 * 128256 * 4 / 1e9, 2), 0.53)
    # rank 32 as in TRL's Colab notebook, which reports ~10.9 GB (GiB: it divides by 1024^3) for this model
    r32 = four + sixteen + m["lora"][32] * BYTES_TRAINED / 1e9
    check("rank 32 by hand, GB", round(r32, 1), 7.0)
    check("TRL's 10.9 GiB in GB", round(10.9 * 1024 ** 3 / 1e9, 1), 11.7)
    check("measured minus by hand, GB", round(10.9 * 1024 ** 3 / 1e9 - r32, 1), 4.7)
    # adapter files, 16 bits
    ad = m["lora"][16] * 2 / 1e9
    check("adapter file, MB", round(ad * 1000), 84)
    check("ten copies / one base and ten adapters, GB", (round(10 * m["total"] * 2 / 1e9), round(m["total"] * 2 / 1e9 + 10 * ad, 1)),
          (161, 16.9))
    # small models: their safetensors totals on Hugging Face, 2026-12-22
    check("Ayb-0.5-0.8B in 16 bits, GB", round(875929152 * 2 / 1e9, 2), 1.75)
    check("Ayb-0.5-4B in 16 bits, GB", round(4666091008 * 2 / 1e9, 1), 9.3)
    # capacity rule of thumb (Schulman et al., 2025): about 2 bits per trained number, about 1 bit per scored token
    cap = 2 * m["lora"][16] / 1e6
    check("rank-16 adapter, megabits", round(cap), 84)
    check("10,000 answers of 30 tokens, megabits", 10000 * 30 / 1e6, 0.3)
    check("20 billion tokens, megabits", 20e9 / 1e6, 20000)
    check("times over", round(20000 / cap), 238)
    return {k: v for k, v in m.items()}, {"four": four, "sixteen": sixteen, "lora": lora_gb, "cap": cap}


# ---------------------------------------------------------------- the toy layer used on four frames
W0 = np.array([[1, 0, 2], [0, 1, 1], [1, 1, 0]], float)
X = np.array([1, 2, 1], float)
A = np.array([[0.5, 1, -0.5]])
B = np.array([[1], [0], [-0.5]], float)
S = 2.0


def toy():
    check("W x", (W0 @ X).tolist(), [3, 3, 3])
    check("A x", (A @ X).tolist(), [2])
    check("B (A x)", (B @ (A @ X)).tolist(), [2, 0, -1])
    check("scaled", (S * B @ (A @ X)).tolist(), [4, 0, -2])
    check("output", (W0 @ X + S * B @ (A @ X)).tolist(), [7, 3, 1])
    check("B A", (B @ A).tolist(), [[0.5, 1, -0.5], [0, 0, 0], [-0.25, -0.5, 0.25]])
    Wm = W0 + S * B @ A
    check("merged", Wm.tolist(), [[2, 2, 1], [0, 1, 1], [0.5, 0, 0.5]])
    check("merged x", (Wm @ X).tolist(), [7, 3, 1])
    check("rank of B A", int(np.linalg.matrix_rank(B @ A)), 1)
    # two training steps, alpha/r = 1, learning rate 0.1, target (5, 3, 3), loss = half the squared error
    t, lr, a, b = np.array([5, 3, 3.0]), 0.1, A.copy(), np.zeros((3, 1))
    log = []
    for _ in range(3):
        out = W0 @ X + (b @ (a @ X))
        g = out - t
        log.append((out.copy(), 0.5 * float(g @ g), np.outer(g, a @ X), np.outer(b.T @ g, X), a.copy(), b.copy()))
        b, a = b - lr * log[-1][2], a - lr * log[-1][3]
    check("step 0", (log[0][0].tolist(), log[0][1]), ([3, 3, 3], 2.0))
    check("grad B, step 1", log[0][2].ravel().tolist(), [-4, 0, 0])
    check("grad A, step 1 is zero", float(np.abs(log[0][3]).max()), 0.0)
    check("B after 1", np.round(log[1][5].ravel(), 6).tolist(), [0.4, 0, 0])
    check("output after 1", round(float(log[1][0][0]), 4), 3.8)
    check("loss after 1", round(log[1][1], 4), 0.72)
    check("grad B, step 2", np.round(log[1][2].ravel(), 6).tolist(), [-2.4, 0, 0])
    check("grad A, step 2", np.round(log[1][3].ravel(), 6).tolist(), [-0.48, -0.96, -0.48])
    check("B after 2", round(float(log[2][5][0, 0]), 6), 0.64)
    check("A after 2", np.round(log[2][4].ravel(), 6).tolist(), [0.548, 1.096, -0.452])
    check("output after 2", round(float(log[2][0][0]), 2), 4.46)
    check("loss after 2", round(log[2][1], 2), 0.14)


# ---------------------------------------------------------------- figures: the job
def fig_job(log):
    rows = [("Barev, vonc es?", "Բարև, ո՞նց ես։"),
            ("Es tary chem tesnum", "Ես տառը չեմ տեսնում։"),
            ("Vaxy jamy hingin handipenq", "Վաղը ժամը հինգին հանդիպենք։")]
    W, H = 5.3, 1.75
    fig, ax = canvas(W, H)
    ax.text(1.2, H - 0.12, "what people type", ha="center", va="center", fontsize=FS, color=GREY)
    ax.text(W - 1.25, H - 0.12, "what we want", ha="center", va="center", fontsize=FS, color=GREY)
    for i, (a, b) in enumerate(rows):
        y = H - 0.68 - i * 0.5
        box(ax, 0.05, y, 2.25, 0.38, a, fc=T_GREY, ec=LIGHT, fs=FS + 0.5)
        arrow(ax, (2.38, y + 0.19), (2.82, y + 0.19), BLUE, 1.4)
        box(ax, 2.9, y, 2.35, 0.38, b, fc=T_BLUE, ec=BLUE, fs=FS + 0.5)
    save(fig, "lora_job.pdf", log)


def fig_tar(log):
    W, H = 5.3, 2.0
    fig, ax = canvas(W, H)
    box(ax, 0.05, 0.8, 0.72, 0.42, "tar", fc=T_GREY, ec=GREY, fs=12)
    letters = [(1.15, "t", ["տ", "թ"]), (1.95, "a", ["ա"]), (2.75, "r", ["ր", "ռ"])]
    for x, lat, opts in letters:
        ax.text(x + 0.18, 1.82, lat, ha="center", va="center", fontsize=FS + 1, color=GREY)
        for k, o in enumerate(opts):
            y = 0.8 if len(opts) == 1 else (1.13 if k == 0 else 0.47)
            box(ax, x, y, 0.36, 0.42, o, fc=T_ORANGE if len(opts) > 1 else "white", ec=ORANGE if len(opts) > 1 else GREY,
                fs=12)
    ax.text(1.75, 0.16, "2 x 1 x 2 = 4 spellings", ha="center", va="center", fontsize=FS_S, color=INK)
    words = [("տար", "take it away", True), ("տառ", "a letter", True), ("թառ", "a tar, the instrument", True),
             ("թար", "not a word on its own", False)]
    for i, (w, g, ok) in enumerate(words):
        y = 1.52 - i * 0.47
        box(ax, 3.45, y, 0.6, 0.38, w, fc=T_GREEN if ok else "white", ec=GREEN if ok else LIGHT, fs=10,
            color=INK if ok else GREY)
        ax.text(4.12, y + 0.19, g, va="center", fontsize=FS_S, color=INK if ok else GREY)
    arrow(ax, (3.15, 1.01), (3.4, 1.01), GREY)
    save(fig, "lora_tar.pdf", log)


def fig_levers(log):
    W, H = 5.3, 1.85
    fig, ax = canvas(W, H)
    box(ax, 1.75, 0.55, 1.35, 0.75, "context window\n(read once,\nthen forgotten)", fc=T_GREY)
    box(ax, 3.45, 0.55, 0.95, 0.75, "the model's\nweights", fc=T_BLUE, ec=BLUE)
    box(ax, 4.72, 0.72, 0.55, 0.42, "answer")
    arrow(ax, (3.1, 0.92), (3.42, 0.92))
    arrow(ax, (4.4, 0.92), (4.7, 0.92))
    box(ax, 0.05, 1.1, 1.25, 0.42, "1  prompt", fc=T_GREEN, ec=GREEN, bold=True)
    box(ax, 0.05, 0.3, 1.25, 0.42, "2  retrieve", fc=T_ORANGE, ec=ORANGE, bold=True)
    arrow(ax, (1.3, 1.31), (1.75, 1.1), GREEN, 1.4)
    arrow(ax, (1.3, 0.51), (1.75, 0.75), ORANGE, 1.4)
    ax.text(0.67, 1.63, "the same text every call", ha="center", va="center", fontsize=FS_S - 0.5, color=GREY)
    ax.text(0.67, 0.18, "a different text per question", ha="center", va="center", fontsize=FS_S - 0.5, color=GREY)
    box(ax, 3.25, 1.42, 1.35, 0.36, "3  fine-tune", fc=T_RED, ec=RED, bold=True)
    arrow(ax, (3.92, 1.42), (3.92, 1.3), RED, 1.4)
    ax.text(3.92, 0.36, "changed for every future call", ha="center", va="center", fontsize=FS_S - 0.5, color=GREY)
    save(fig, "lora_levers.pdf", log)


def fig_decision(log):
    W, H = 5.4, 2.55
    fig, ax = canvas(W, H)
    qs = [("Can you score an answer?\n50 to 100 fixed examples", "build the test set first", T_GREY, GREY),
          ("Does a good prompt with examples\nalready reach your target?", "stop: ship the prompt", T_GREEN, GREEN),
          ("Is the gap missing facts\n(your documents, today's prices)?", "retrieve them, or query a database", T_ORANGE, ORANGE),
          ("Is it a habit: a format, a style,\none narrow job done very often?", "try a bigger model, or split the task", T_GREY, GREY)]
    ans = ["no", "yes", "yes", "no"]
    down = ["yes", "no", "no", "yes"]
    for i, (q, a, fc, ec) in enumerate(qs):
        y = H - 0.5 - i * 0.56
        box(ax, 0.05, y, 2.5, 0.44, q, fc="white", ec=BLUE)
        arrow(ax, (2.55, y + 0.22), (3.12, y + 0.22), GREY)
        ax.text(2.83, y + 0.3, ans[i], ha="center", va="center", fontsize=FS_S, color=GREY)
        box(ax, 3.15, y + 0.03, 2.2, 0.38, a, fc=fc, ec=ec)
        if i < 3:
            arrow(ax, (1.3, y), (1.3, y - 0.12), BLUE, 1.1, ms=7)
            ax.text(1.42, y - 0.06, down[i], ha="left", va="center", fontsize=FS_S, color=BLUE)
    arrow(ax, (1.3, H - 0.5 - 3 * 0.56), (1.3, 0.24), RED, 1.2, ms=7)
    ax.text(1.42, 0.3, down[3], ha="left", va="center", fontsize=FS_S, color=RED)
    ax.text(1.3, 0.12, "fine-tune", ha="center", va="center", fontsize=FS + 1, color=RED, fontweight="bold")
    save(fig, "lora_decision.pdf", log)


def fig_knowledge(log):
    # Ovadia et al. (2023), Table 2: accuracy on multiple-choice questions about events after the models' cutoff.
    # "Fine-tuned" is their better variant (each fact in several paraphrases, FT-par).
    T = {"Mistral 7B": (0.481, 0.588, 0.875, 0.830), "Llama 2 7B": (0.353, 0.392, 0.585, 0.520),
         "Orca 2 7B": (0.456, 0.566, 0.876, 0.826)}
    for k, v in T.items():
        check(f"{k}: retrieval alone is best", max(v), v[2])
    fig, ax = plt.subplots(figsize=(4.6, 1.85))
    names = ["base model", "fine-tuned on the articles", "base + retrieval", "fine-tuned + retrieval"]
    cols = [LIGHT, RED, BLUE, ORANGE]
    w = 0.2
    for j in range(4):
        x = np.arange(3) + (j - 1.5) * w
        b = ax.bar(x, [100 * v[j] for v in T.values()], w * 0.92, color=cols[j], label=names[j])
        ax.bar_label(b, fmt="%.1f", fontsize=6.4, padding=1)
    ax.set_xticks(range(3), list(T))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("accuracy, %")
    ax.legend(frameon=False, fontsize=6.5, ncol=4, loc="lower center", bbox_to_anchor=(0.46, 1.0), columnspacing=0.9,
              handlelength=1.0, handletextpad=0.4)
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_knowledge.pdf", log)


# ---------------------------------------------------------------- figures: the bill
def fig_bill(log):
    parts = [("the weight\nitself (bf16)", 2, BLUE), ("its gradient\n(16-bit)", 2, ORANGE), ("an exact\n32-bit copy", 4, GREY),
             ("Adam: running\nmean", 4, RED), ("Adam: running\nsquare", 4, "#8E1B1B")]
    fig, ax = canvas(5.3, 1.45)
    x, s = 0.08, 5.14 / 16
    for name, b, c in parts:
        w = b * s
        rect(ax, x, 0.52, w, 0.42, c, "white", 1.2)
        ax.text(x + w / 2, 0.73, f"{b * 8} GB", ha="center", va="center", color="white", fontsize=FS, fontweight="bold")
        ax.text(x + w / 2, 0.46, name, ha="center", va="top", fontsize=6.6, color=INK, linespacing=1.05)
        ax.text(x + w / 2, 1.02, f"{b} bytes", ha="center", va="center", fontsize=FS_S, color=GREY)
        x += w
    y = 1.17
    ax.plot([0.08 + 2 * s + 0.02, 5.2], [y, y], color=RED, lw=1)
    ax.text((0.08 + 2 * s + 5.2) / 2, y + 0.1, "there only because the weight is trained: 14 of 16 bytes", ha="center",
            va="center", fontsize=FS, color=RED)
    save(fig, "lora_bill.pdf", log)


# ---------------------------------------------------------------- figures: LoRA step by step
def fig_sheet(log):
    fig, ax = canvas(5.2, 1.5)
    ba = (B @ A).tolist()
    ax.text(0.42, 1.38, "B", ha="center", va="center", fontsize=FS, color=RED, fontweight="bold")
    matrix(ax, 0.22, 1.24, B.tolist(), 0.42, T_RED, RED, h=0.34)
    ax.text(1.0, 0.73, "x", ha="center", va="center", fontsize=FS + 1)
    ax.text(1.85, 1.08, "A", ha="center", va="center", fontsize=FS, color=BLUE, fontweight="bold")
    matrix(ax, 1.22, 0.9, A.tolist(), 0.42, T_BLUE, BLUE, h=0.34)
    ax.text(2.68, 0.73, "=", ha="center", va="center", fontsize=FS + 2)
    ax.text(3.5, 1.38, "B A", ha="center", va="center", fontsize=FS, fontweight="bold")
    cols = [[T_BLUE] * 3, ["white"] * 3, ["#E6EBF6"] * 3]
    matrix(ax, 2.87, 1.24, ba, 0.42, colors=cols, ec=GREY, h=0.34)
    for i, tx in enumerate(["1 x A", "0 x A", "-0.5 x A"]):
        ax.text(4.22, 1.07 - i * 0.34, tx, va="center", fontsize=FS_S, color=BLUE)
    ax.text(2.6, 0.08, "3 + 3 = 6 numbers describe 9", ha="center", va="center", fontsize=FS_S, color=GREY)
    save(fig, "lora_sheet.pdf", log)


def fig_ayb(log):
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib.font_manager as fm
    n = 64
    im = Image.new("L", (n, n), 0)
    f = ImageFont.truetype(fm.findfont("DejaVu Serif"), 66)
    d = ImageDraw.Draw(im)
    b = d.textbbox((0, 0), "Ա", font=f)
    d.text(((n - (b[2] - b[0])) / 2 - b[0], (n - (b[3] - b[1])) / 2 - b[1]), "Ա", font=f, fill=255)
    M = np.asarray(im, float) / 255
    U, s, Vt = np.linalg.svd(M)
    rs = [1, 2, 4, 8]
    share = {r: float((s[:r] ** 2).sum() / (s ** 2).sum()) for r in rs}
    check("numbers in rank 8 / in the picture", (8 * 128, 64 * 64), (1024, 4096))
    log.info(f"Ayb: rank {np.linalg.matrix_rank(M)}; energy kept {share}")
    fig, axs = plt.subplots(1, 5, figsize=(5.3, 1.5))
    for a, r in zip(axs, rs + [None]):
        Z = M if r is None else (U[:, :r] * s[:r]) @ Vt[:r]
        a.imshow(Z, cmap="Blues", vmin=0, vmax=1)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title("the matrix" if r is None else f"rank {r}", fontsize=FS, pad=3)
        a.set_xlabel("4,096 numbers" if r is None else f"{r * 128:,} numbers", fontsize=FS_S, labelpad=2)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    save(fig, "lora_ayb_rank.pdf", log)
    return share


def fig_forward(log):
    fig, ax = canvas(5.3, 2.2)
    col = lambda v: [[q] for q in v]
    ax.text(0.26, 1.86, "x", ha="center", fontsize=FS, fontweight="bold")
    matrix(ax, 0.1, 1.8, col(X), 0.32, "white", h=0.28)
    # frozen path
    arrow(ax, (0.5, 1.55), (1.0, 1.72), GREY)
    ax.text(1.5, 2.08, "W (frozen)", ha="center", va="center", fontsize=FS_S, color=GREY)
    matrix(ax, 1.05, 2.0, W0.tolist(), 0.3, T_GREY, h=0.26)
    arrow(ax, (2.0, 1.6), (2.75, 1.6), GREY)
    ax.text(2.99, 2.08, "W x", ha="center", va="center", fontsize=FS_S, color=GREY)
    matrix(ax, 2.83, 2.0, col(W0 @ X), 0.32, "white", h=0.26)
    # adapter path
    arrow(ax, (0.5, 1.2), (0.86, 0.62), BLUE)
    ax.text(1.38, 0.84, "A", ha="center", va="center", fontsize=FS_S, color=BLUE, fontweight="bold")
    matrix(ax, 0.92, 0.74, A.tolist(), 0.31, T_BLUE, BLUE, h=0.28)
    arrow(ax, (1.87, 0.6), (2.08, 0.6), BLUE)
    matrix(ax, 2.1, 0.74, [[2]], 0.3, "white", BLUE, h=0.28)
    ax.text(2.25, 0.36, "A x: one\nnumber", ha="center", va="center", fontsize=6.6, color=BLUE)
    arrow(ax, (2.42, 0.6), (2.64, 0.6), RED)
    ax.text(2.85, 1.1, "B", ha="center", va="center", fontsize=FS_S, color=RED, fontweight="bold")
    matrix(ax, 2.67, 1.02, B.tolist(), 0.36, T_RED, RED, h=0.28)
    arrow(ax, (3.06, 0.6), (3.34, 0.6), RED)
    ax.text(3.2, 0.74, "x 2", ha="center", va="center", fontsize=FS_S, color=INK)
    matrix(ax, 3.37, 1.02, col(S * B @ (A @ X)), 0.34, "white", RED, h=0.28)
    ax.text(3.54, 0.08, "the correction", ha="center", va="center", fontsize=FS_S, color=RED)
    # sum
    arrow(ax, (3.18, 1.6), (4.2, 1.35), GREY)
    arrow(ax, (3.74, 0.65), (4.2, 1.1), RED)
    ax.text(4.32, 1.23, "+", ha="center", va="center", fontsize=13)
    arrow(ax, (4.43, 1.23), (4.68, 1.23), INK)
    matrix(ax, 4.72, 1.65, col(W0 @ X + S * B @ (A @ X)), 0.36, T_GREEN, GREEN, h=0.28)
    ax.text(4.9, 1.75, "output", ha="center", va="center", fontsize=FS_S, color=GREEN)
    save(fig, "lora_forward.pdf", log)


def fig_shapes(log):
    fig, ax = canvas(4.9, 1.75)
    s = 1.3
    rect(ax, 0.1, 0.22, s, s, T_GREY)
    ax.text(0.1 + s / 2, 0.22 + s / 2, "W, frozen\n4,096 x 4,096\n= 16,777,216", ha="center", va="center", fontsize=FS_S)
    ax.text(1.62, 0.87, "+", ha="center", va="center", fontsize=13)
    t = 0.05                                             # to scale 16 of 4,096 is 0.005 in: drawn 10 times thicker
    rect(ax, 1.86, 0.22, t, s, RED, RED, 0.2)
    ax.text(1.88, 0.1, "B: 4,096 x 16", ha="center", va="center", fontsize=FS_S, color=RED)
    rect(ax, 2.02, 0.22 + s - t, s, t, BLUE, BLUE, 0.2)
    ax.text(2.02 + s / 2, 1.33, "A: 16 x 4,096", ha="center", va="center", fontsize=FS_S, color=BLUE)
    ax.text(2.02 + s / 2, 0.8, "16 x (4,096 + 4,096)\n= 131,072 numbers\n0.78% of W", ha="center", va="center", fontsize=FS)
    ax.text(4.15, 0.87, "drawn 10 times\ntoo thick: at true\nscale you would\nnot see them", ha="center", va="center",
            fontsize=FS_S, color=GREY)
    save(fig, "lora_shapes.pdf", log)


def fig_alpha(log):
    # Random matrices: A with rows of length ~1, B with entries of one fixed size, x of length 1. The size of B A x
    # grows like sqrt(r) because r independent contributions add up like a random walk. alpha = 16.
    rng = np.random.default_rng(SEED)
    d, alpha, rs = 512, 16, [4, 8, 16, 32, 64, 128]
    raw = []
    for r in rs:
        v = []
        for _ in range(40):
            x = rng.normal(size=d) / math.sqrt(d)
            v.append(np.linalg.norm(rng.normal(size=(d, r)) @ (rng.normal(size=(r, d)) @ x)) / math.sqrt(d))
        raw.append(np.mean(v))
    raw = np.array(raw)
    a = raw * alpha / np.array(rs)
    b = raw * alpha / np.sqrt(rs)
    a, b = a / a[1], b / b[1]                     # both 1 at rank 8
    i64 = rs.index(64)
    log.info(f"alpha: size at rank 64 relative to rank 8: alpha/r {a[i64]:.2f}, alpha/sqrt(r) {b[i64]:.2f}")
    check("alpha/r, rank 64 against 8, by hand", round(math.sqrt(8) / 8, 2), 0.35)
    check("alpha/r, rank 64 against 8, drawn", a[i64], 0.35, 0.03)
    check("alpha/sqrt(r) stays near 1", b[i64], 1.0, 0.07)
    fig, ax = plt.subplots(figsize=(2.75, 1.75))
    ax.plot(rs, a, "o-", color=RED, ms=4, lw=1.5)
    ax.plot(rs, b, "s-", color=BLUE, ms=4, lw=1.5)
    ax.text(15, b[2] + 0.13, r"scale $\alpha/\sqrt{r}$ (rsLoRA)", color=BLUE, fontsize=FS_S)
    ax.text(5.2, a[1] - 0.62, r"scale $\alpha/r$ (LoRA)", color=RED, fontsize=FS_S)
    ax.set_xscale("log", base=2)
    ax.set_xticks(rs, [str(r) for r in rs])
    ax.set_ylim(0, 1.65)
    ax.set_xlabel("rank r, with alpha fixed at 16")
    ax.set_ylabel("size of the update\n(rank 8 = 1)")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_alpha.pdf", log)


def fig_layers(log):
    fig, ax = plt.subplots(figsize=(5.2, 1.85))
    full = [i * o / 1e6 for _, i, o in MODULES]
    lora = [16 * (i + o) for _, i, o in MODULES]
    x = np.arange(7)
    cols = [BLUE] * 4 + [ORANGE] * 3
    b = ax.bar(x, full, 0.62, color=cols)
    ax.bar_label(b, labels=[f"{v:.1f}M" for v in full], fontsize=FS_S, padding=1)
    for i, v in enumerate(lora):
        ax.text(i, -20, f"+ {v:,}", ha="center", va="center", fontsize=6.6, color=RED)
    ax.set_xticks(x, [f"{n}" for n, _, _ in MODULES])
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_ylim(0, 72)
    ax.set_yticks([0, 25, 50])
    ax.set_ylabel("weights in the matrix\n(millions)")
    ax.text(1.5, 58, "attention", ha="center", color=BLUE, fontsize=FS)
    ax.text(5, 67.5, "feed-forward (MLP): 81% of the block", ha="center", color="#9A6A00", fontsize=FS)
    ax.text(-0.75, -20, "rank 16:", ha="right", va="center", fontsize=6.6, color=RED)
    clean(ax)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.97, bottom=0.25)
    save(fig, "lora_layers.pdf", log)


# ---------------------------------------------------------------- figures: why low rank
def fig_hu(log):
    # Hu et al. (2021), Table 6: WikiSQL validation accuracy of GPT-3 175B (+-0.5%)
    rs = [1, 2, 4, 8, 64]
    T = {"q only": ([68.8, 69.6, 70.5, 70.4, 70.0], LIGHT), "q and v": ([73.4, 73.3, 73.7, 73.8, 73.5], BLUE),
         "q, k, v, o": ([74.1, 73.7, 74.0, 74.0, 73.9], RED)}
    check("q and v, rank 1 and rank 64", (T["q and v"][0][0], T["q and v"][0][-1]), (73.4, 73.5))
    fig, ax = plt.subplots(figsize=(3.0, 1.85))
    for (k, (v, c)), dy in zip(T.items(), (-0.9, -0.75, 0.55)):
        ax.plot(range(5), v, "o-", color=c, ms=4, lw=1.5)
        ax.text(4.05, v[-1] + dy, k, color=GREY if c == LIGHT else c, fontsize=FS_S, ha="right", va="center")
    ax.set_xticks(range(5), [str(r) for r in rs])
    ax.set_ylim(66, 76)
    ax.set_xlabel("rank")
    ax.set_ylabel("accuracy, % (WikiSQL)")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_hu_rank.pdf", log)


def recall1(r):
    return sum(x == 1 for x in r) / len(r)


def fig_lowrank(log):
    F = load_json("lora_lowrank_full.json")
    L = load_json("lora_lowrank_lora_r8.json")
    base, full, lora = (recall1(F["ranks_before"]["test"]), recall1(F["ranks_after"]["test"]), recall1(L["ranks_after"]["test"]))
    cut = {int(k): recall1(v) for k, v in F["ranks_cut"].items()}
    en = {}
    for r in (1, 4, 16, 64):
        en[r] = float(np.mean([sum(x * x for x in s[:r]) / sum(x * x for x in s) for s in F["singular_values"].values()]))
    pc = lambda v: round(100 * v)
    check("before, full, LoRA rank 8, %", (pc(base), pc(full), pc(lora)), (30, 81, 79))
    check("cut to 1, 4, 16, 64, %", [pc(cut[r]) for r in (1, 4, 16, 64)], [73, 74, 80, 81])
    check("share of the update in 1 sheet, %", pc(en[1]), 22)
    check("weights trained", (F["n_trained"], L["n_trained"], pc(L["n_trained"] / F["n_trained"])), (21233664, 663552, 3))
    check("sheets per update", {len(s) for s in F["singular_values"].values()}, {384})
    log.info(f"low rank: base {base:.3f}, full {full:.3f}, LoRA r8 {lora:.3f}; cut {cut}; energy {en}")
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 1.62), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    xs = list(cut)
    ax.axhline(100 * base, color=GREY, ls=":", lw=1)
    ax.axhline(100 * full, color=BLUE, ls="--", lw=1)
    ax.plot(range(len(xs)), [100 * cut[r] for r in xs], "o-", color=RED, ms=5, lw=1.5)
    for i, r in enumerate(xs):
        ax.text(i, 100 * cut[r] - 8.5, f"{100 * cut[r]:.0f}", ha="center", va="center", fontsize=FS_S, color=RED)
    ax.set_xticks(range(len(xs)), [str(r) for r in xs])
    ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.set_xlabel("directions kept in each of the 72 updates")
    ax.set_ylabel("right sentence first, %")
    ax.text(len(xs) - 0.62, 100 * full + 3, f"full update: {100 * full:.0f}", ha="right", fontsize=FS_S, color=BLUE)
    ax.text(len(xs) - 0.62, 100 * base + 2.5, f"before training: {100 * base:.0f}", ha="right", fontsize=FS_S, color=GREY)
    ax.set_ylim(100 * base - 8, min(108, 100 * full + 14))
    clean(ax)
    ax = axs[1]
    b = ax.bar(range(len(en)), [100 * v for v in en.values()], 0.6, color=ORANGE)
    ax.bar_label(b, fmt="%.0f%%", fontsize=FS_S, padding=1)
    ax.set_xticks(range(len(en)), [str(r) for r in en])
    ax.set_ylim(0, 110)
    ax.set_xlabel("directions kept")
    ax.set_ylabel("share of the update's\nsize (squared)")
    clean(ax)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "lora_lowrank.pdf", log)
    return {"base": base, "full": full, "lora_r8": lora, "cut": cut, "energy": en, "n_full": F["n_trained"],
            "n_lora": L["n_trained"], "n_model": F["n_model"],
            "controls": {k: [recall1(F["ranks_before"][k]), recall1(F["ranks_after"][k]), recall1(L["ranks_after"][k])]
                         for k in ("control_hy", "control_en")}}


def fig_biderman(log):
    # Biderman et al. (2024), section 4.1: Llama 2 7B on ~110K code instructions, HumanEval pass rate; ranks 16 and 64
    # and 256 at epoch 4, full fine-tuning at its best (epoch 8)
    v = [("rank 16", 35.8, RED), ("rank 64", 41.7, RED), ("rank 256", 49.8, RED), ("full\nfine-tuning", 49.7, BLUE)]
    fig, ax = plt.subplots(figsize=(2.7, 1.8))
    b = ax.bar(range(4), [x[1] for x in v], 0.62, color=[x[2] for x in v])
    ax.bar_label(b, fmt="%.1f", fontsize=FS_S, padding=1)
    ax.set_xticks(range(4), [x[0] for x in v])
    ax.set_ylim(0, 58)
    ax.set_ylabel("programs that pass\nthe tests, %")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_biderman.pdf", log)


def fig_capacity(cap, log):
    fig, ax = plt.subplots(figsize=(5.2, 1.45))
    rows = [("10,000 short answers (30 scored tokens each)", 0.3, GREEN), ("a rank-16 adapter on Llama 3.1 8B", cap, BLUE),
            ("20 billion tokens of new text", 20000, RED)]
    y = [2, 1, 0]
    b = ax.barh(y, [r[1] for r in rows], 0.55, color=[r[2] for r in rows], left=0)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 4e5)
    ax.set_xticks([0.1, 1, 10, 100, 1000, 10000, 100000], ["0.1", "1", "10", "100", "1,000", "10,000", "100,000"])
    ax.minorticks_off()
    ax.bar_label(b, labels=["0.3", "84", "20,000"], fontsize=FS, padding=3)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("millions of bits (log scale)")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_capacity.pdf", log)


# ---------------------------------------------------------------- figures: after training
def fig_merge(log):
    fig, ax = canvas(5.2, 1.35)
    c, h = 0.38, 0.32
    ax.text(0.65, 1.22, "W", ha="center", va="center", fontsize=FS, fontweight="bold", color=GREY)
    matrix(ax, 0.08, 1.1, W0.tolist(), c, T_GREY, h=h)
    ax.text(1.5, 0.62, "+ 2 x", ha="center", va="center", fontsize=FS + 1)
    ax.text(2.42, 1.22, "B A", ha="center", va="center", fontsize=FS, fontweight="bold", color=RED)
    matrix(ax, 1.82, 1.1, (B @ A).tolist(), 0.42, T_RED, RED, h=h)
    ax.text(3.32, 0.62, "=", ha="center", va="center", fontsize=FS + 2)
    ax.text(4.2, 1.22, "W', one ordinary matrix", ha="center", va="center", fontsize=FS, fontweight="bold", color=GREEN)
    matrix(ax, 3.6, 1.1, (W0 + S * B @ A).tolist(), 0.4, T_GREEN, GREEN, h=h)
    save(fig, "lora_merge.pdf", log)


def fig_many(m, log):
    fig, ax = canvas(5.3, 1.95)
    box(ax, 0.05, 0.62, 1.45, 0.85, "one frozen base\nin GPU memory\n16.1 GB", fc=T_GREY, ec=GREY, fs=FS)
    names = ["translit fixer", "JSON from job posts", "support tone"]
    for i, n in enumerate(names):
        y = 1.4 - i * 0.52
        box(ax, 2.1, y, 1.45, 0.4, f"{n}\n84 MB", fc=T_RED, ec=RED, fs=6.8)
        arrow(ax, (2.1, y + 0.2), (1.52, 1.05), RED, 1.0)
        box(ax, 4.05, y + 0.03, 1.2, 0.34, f"request {i + 1}", fc="white", ec=BLUE)
        arrow(ax, (4.05, y + 0.2), (3.57, y + 0.2), BLUE, 1.0)
    ax.text(2.82, 0.12, "each request names its adapter; the big matrix product is shared", ha="center", va="center",
            fontsize=FS_S, color=GREY)
    save(fig, "lora_many.pdf", log)


# ---------------------------------------------------------------- figures: QLoRA
def fig_what4bit(m, g, log):
    fig, ax = canvas(5.3, 1.75)
    tot = 2 * m["total"] / 1e9
    s = 5.0 / tot
    # row 1: everything in 16 bits
    lin16, emb16 = m["linear"] * 2 / 1e9, g["sixteen"]
    ax.text(0.08, 1.64, "in 16 bits: 16.1 GB", va="center", fontsize=FS, color=INK)
    rect(ax, 0.08, 1.12, emb16 * s, 0.4, GREY, "white", 1)
    rect(ax, 0.08 + emb16 * s, 1.12, lin16 * s, 0.4, BLUE, "white", 1)
    ax.text(0.08 + emb16 * s / 2, 1.32, "2.1", ha="center", va="center", color="white", fontsize=FS_S, fontweight="bold")
    ax.text(0.08 + (emb16 + lin16 / 2) * s, 1.32, "7 matrices x 32 blocks: 6.98 billion weights, 14.0 GB", ha="center",
            va="center", color="white", fontsize=FS_S, fontweight="bold")
    check("linear weights in 16 bits, GB", round(lin16, 1), 14.0)
    ax.text(0.08, 0.9, "QLoRA: 5.7 GB + adapters", va="center", fontsize=FS, color=INK)
    y = 0.38
    rect(ax, 0.08, y, emb16 * s, 0.4, GREY, "white", 1)
    ax.text(0.08 + emb16 * s / 2, y + 0.2, "2.1", ha="center", va="center", color="white", fontsize=FS_S, fontweight="bold")
    rect(ax, 0.08 + emb16 * s, y, g["four"] * s, 0.4, "#7F99CF", "white", 1)
    ax.text(0.08 + (emb16 + g["four"] / 2) * s, y + 0.2, "4-bit: 3.6", ha="center", va="center", fontsize=FS_S,
            fontweight="bold")
    x3 = 0.08 + (emb16 + g["four"]) * s
    rect(ax, x3, y, g["lora"] * s, 0.4, RED, "white", 1)
    ax.text(x3 + g["lora"] * s + 0.06, y + 0.2, "adapters, 32-bit, the only trained part: 0.67", va="center", fontsize=FS_S,
            color=RED)
    ax.text(0.08, 0.2, "embedding table and output head: 1.05 billion weights, left in 16 bits", va="center", fontsize=FS_S,
            color=GREY)
    save(fig, "lora_what4bit.pdf", log)


def nf4_levels():
    """QLoRA's formula: quantiles of the standard normal, 8 above zero, 7 below, and zero, scaled to [-1, 1]."""
    from scipy.stats import norm
    off = 0.9677083
    pos = norm.ppf(np.linspace(off, 0.5, 9)[:-1])
    neg = -norm.ppf(np.linspace(off, 0.5, 8)[:-1])
    v = np.sort(np.concatenate([pos, neg, [0.0]]))
    v = v / v.max()
    check("16 levels, from -1 to 1", (len(v), round(v[0], 3), round(v[-1], 3)), (16, -1.0, 1.0))
    # the table in bitsandbytes' source, first positive levels
    check("bitsandbytes' table", [round(float(x), 4) for x in v[8:11]], [0.0796, 0.1609, 0.2461])
    return v


def fig_nf4(log):
    from safetensors import safe_open
    from pathlib import Path
    snap = Path.home() / ".cache/huggingface/hub/models--intfloat--multilingual-e5-small/snapshots"
    snap = snap / "614241f622f53c4eeff9890bdc4f31cfecc418b3" / "model.safetensors"
    lev = nf4_levels()
    even = np.arange(-7, 8) / 7
    normd, err, n = [], {"nf4": 0.0, "even": 0.0}, 0
    with safe_open(str(snap), framework="np") as f:
        keys = [k for k in f.keys() if k.startswith("encoder.layer.") and k.endswith("weight")
                and "LayerNorm" not in k]
        check("weight matrices", len(keys), 72)
        for k in keys:
            w = f.get_tensor(k).astype(np.float32).ravel()
            w = w[: len(w) // 64 * 64].reshape(-1, 64)
            sc = np.abs(w).max(1, keepdims=True)
            z = w / sc
            for name, L in (("nf4", lev), ("even", even)):
                mid = (L[1:] + L[:-1]) / 2
                err[name] += float((((L[np.searchsorted(mid, z)] - z) * sc) ** 2).sum())
            n += w.size
            normd.append(z.ravel()[:: 97])
    rms = {k: math.sqrt(v / n) for k, v in err.items()}
    gain = 100 * (1 - rms["nf4"] / rms["even"])
    z = np.concatenate(normd)
    check("NF4 error, % smaller", round(gain), 19)
    log.info(f"NF4 on {n:,} real weights in blocks of 64: rms error {rms}, NF4 {gain:.1f}% smaller")
    fig, axs = plt.subplots(2, 1, figsize=(3.3, 2.0), sharex=True)
    for ax, L, c, t in ((axs[0], even, GREY, "15 even levels (LLM-12)"), (axs[1], lev, BLUE, "NF4: 16 levels, dense near 0")):
        ax.hist(z, bins=90, color=T_ORANGE, density=True)
        for v in L:
            ax.axvline(v, color=c, lw=0.9)
        ax.set_yticks([])
        ax.set_title(t, fontsize=FS, loc="left", pad=2, color=c)
        ax.spines["left"].set_visible(False)
        clean(ax)
        ax.set_xlim(-1.03, 1.03)
    axs[1].set_xlabel("weight / largest weight of its block of 64")
    fig.tight_layout(pad=0.3, h_pad=0.4)
    save(fig, "lora_nf4.pdf", log)
    # by hand, on LLM-12's four weights
    w = np.array([0.5, -1.1, 0.3, 2.4])
    q = lev[np.abs(lev[None] - (w / 2.4)[:, None]).argmin(1)] * 2.4
    check("NF4 on LLM-12's four weights", np.round(q, 2).tolist(), [0.59, -0.95, 0.39, 2.4])
    return {"rms": rms, "gain_percent": gain, "weights": n, "levels": [round(float(x), 4) for x in lev]}


def fig_flow(log):
    fig, ax = canvas(5.3, 1.95)
    box(ax, 0.05, 0.85, 0.5, 0.42, "x\n16-bit", fs=6.8)
    box(ax, 1.0, 1.28, 1.05, 0.5, "W in 4 bits\nfrozen, stored", fc=T_BLUE, ec=BLUE)
    box(ax, 2.35, 1.28, 1.2, 0.5, "unpacked to 16\nbits, used, dropped", fc="white", ec=BLUE, fs=6.6)
    box(ax, 1.0, 0.35, 0.75, 0.42, "A\n32-bit", fc=T_RED, ec=RED, fs=6.8)
    box(ax, 2.55, 0.35, 0.75, 0.42, "B\n32-bit", fc=T_RED, ec=RED, fs=6.8)
    box(ax, 4.62, 0.85, 0.63, 0.42, "output", fs=6.8)
    ax.text(4.22, 1.06, "+", ha="center", va="center", fontsize=14)
    arrow(ax, (0.55, 1.15), (0.98, 1.45), INK)
    arrow(ax, (2.05, 1.53), (2.33, 1.53), INK)
    arrow(ax, (3.55, 1.5), (4.12, 1.15), INK)
    arrow(ax, (0.55, 0.98), (0.98, 0.62), INK)
    arrow(ax, (1.75, 0.62), (2.53, 0.62), INK)
    arrow(ax, (3.3, 0.62), (4.12, 0.99), INK)
    arrow(ax, (4.32, 1.06), (4.6, 1.06), INK)
    arrow(ax, (4.1, 0.86), (3.32, 0.45), RED, 1.3, ls="--")
    arrow(ax, (2.53, 0.44), (1.77, 0.44), RED, 1.3, ls="--")
    arrow(ax, (0.98, 0.44), (0.42, 0.8), RED, 1.3, ls="--")
    arrow(ax, (4.05, 1.32), (3.57, 1.62), RED, 1.0, ls="--")
    arrow(ax, (2.33, 1.66), (2.07, 1.66), RED, 1.0, ls="--")
    arrow(ax, (0.98, 1.6), (0.42, 1.3), RED, 1.0, ls="--")
    ax.text(2.65, 0.13, "dashed: the gradient. It updates A and B, passes through W, and never changes W",
            ha="center", va="center", fontsize=FS_S, color=RED)
    save(fig, "lora_flow.pdf", log)


def fig_t4(m, g, log):
    rows = [("full fine-tuning", [(128, RED, "")]), ("LoRA, base in 16 bits", [(2 * m["total"] / 1e9, GREY, ""), (g["lora"], RED, "")]),
            ("QLoRA, base in 4 bits", [(g["four"] + g["sixteen"], "#7F99CF", ""), (g["lora"], RED, "")])]
    fig, ax = plt.subplots(figsize=(5.2, 1.4))
    for i, (n, parts) in enumerate(rows):
        x = 0
        for v, c, _ in parts:
            ax.barh(2 - i, v, 0.55, left=x, color=c, edgecolor="white", linewidth=0.8)
            x += v
        if i == 0:
            ax.text(30.6, 2, "to 128 GB", va="center", ha="right", color="white", fontsize=FS, fontweight="bold")
        else:
            ax.text(x + 0.35, 2 - i, f"{x:.1f} GB" + (" + activations" if i == 2 else ""), va="center", fontsize=FS)
    ax.axvline(T4_GB, color=GREEN, ls="--", lw=1.2)
    ax.text(T4_GB + 0.3, 0.55, "T4: 16 GB", color=GREEN, fontsize=FS, va="center")
    ax.set_xlim(0, 31)
    ax.set_ylim(-0.45, 2.45)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("GB for Llama 3.1 8B, rank 16 on every linear layer (by hand)")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_t4.pdf", log)


def main():
    log = setup_logging("lora_figs")
    t0 = time.time()
    m, g = by_hand()
    toy()
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    R = {"date": time.strftime("%Y-%m-%d"), "llama_3_1_8b": m, "gb": g}
    jobs = {"job": lambda: fig_job(log), "tar": lambda: fig_tar(log), "levers": lambda: fig_levers(log),
            "decision": lambda: fig_decision(log), "knowledge": lambda: fig_knowledge(log), "bill": lambda: fig_bill(log),
            "sheet": lambda: fig_sheet(log), "ayb": lambda: fig_ayb(log), "forward": lambda: fig_forward(log),
            "shapes": lambda: fig_shapes(log), "alpha": lambda: fig_alpha(log), "layers": lambda: fig_layers(log),
            "hu": lambda: fig_hu(log), "lowrank": lambda: fig_lowrank(log), "biderman": lambda: fig_biderman(log),
            "capacity": lambda: fig_capacity(g["cap"], log), "merge": lambda: fig_merge(log),
            "many": lambda: fig_many(m, log), "what4bit": lambda: fig_what4bit(m, g, log), "nf4": lambda: fig_nf4(log),
            "flow": lambda: fig_flow(log), "t4": lambda: fig_t4(m, g, log)}
    for k, f in jobs.items():
        if not only or k in only:
            R[k] = f()
    if not only:
        R = {k: v for k, v in R.items() if v is not None}
        (RESULTS / "lora_figs.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    log.info(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
