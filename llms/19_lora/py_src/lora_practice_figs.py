"""Figures for LLM-13, part 2: the data, the run and its price, how it fails. Part 1 (the mechanism) is lora_figs.py.

Every number a slide prints is asserted here with check(). Measured inputs: results/lora_gpt2.json (2026-10-06),
results/lora_lowrank_*.json (2026-12-22). Published inputs: next to each number, with the page and the date read.

Into llms/19_lora/fig/:
  lora_checkpoint.pdf     gradient checkpointing: which activations are kept (drawing; numbers from QLoRA, 2023)
  lora_example.pdf        one pair as the exact string the model trains on (Qwen3.5's template, thinking off)
  lora_mask.pdf           which tokens count in the loss
  lora_maskloss.pdf       twenty tokens, by hand: what an unmasked loss mostly measures (toy)
  lora_variants.pdf       one sentence typed three ways, sampled from YerevaNN's 2016 letter table
  lora_size.pdf           how many examples four published or measured runs used
  lora_curve.pdf          two learning curves (illustrative)
  lora_leak.pdf           siblings of one sentence on both sides of the split
  lora_tokens.pdf         tokens per Armenian word, four tokenizers (Ayb model card, 2026)
  lora_cost.pdf           one run on five machines, by hand from official prices
  lora_breakeven.pdf      a hosted small model against a rented GPU that runs all month, by hand
  lora_loss.pdf           measured: the GPT-2 demo's training loss
  lora_answers.pdf        measured: its twenty answers, and which of them are copies of training answers
  lora_overfit.pdf        training and validation loss (illustrative)
  lora_p40.pdf            probability per token against whole sentences right (by hand)
  lora_cer.pdf            character error rate on one sentence, by hand
  lora_forget.pdf         measured: two searches the small experiment never trained on, before and after

Run (repo root, ~40 s):  ./ma/.venv/Scripts/python.exe llms/19_lora/py_src/lora_practice_figs.py
"""
import json
import math
import sys
import time

import numpy as np

from lora_common import (BLUE, FS, FS_S, GREEN, GREY, INK, LIGHT, ORANGE, RED, RESULTS, SEED, T_BLUE, T_GREEN, T_GREY,
                         T_ORANGE, T_RED, arrow, box, canvas, check, clean, load_json, plt, rect, save, setup_logging)
from lora_gpt2_demo import PREFIX, TRAIN

SENTENCE = "Ես տառը չեմ տեսնում"
TYPED = "es tary chem tesnum"

# prices, all read on 2026-12-22
PRICE = {"colab_unit": 9.99 / 100,        # colab.research.google.com/signup: $9.99 for 100 compute units
         "colab_t4_units": 1.19,          # units per hour, NOT published by Google: measured by mccormickml.com, 2026-03-10
         "l4": 0.69, "rtx4090": 0.89,     # runpod.io/pricing, Secure Cloud, per hour
         "together_lora": 0.34, "together_min": 4.00,          # together.ai/pricing: LoRA SFT, Qwen3.5 4B, per 1M tokens
         "luna_in": 0.10, "luna_out": 0.50}                    # developers.openai.com/api/docs/pricing, GPT-6 Luna, per 1M
# the example run; the first three lines are assumptions to replace with your own numbers
RUN = {"pairs": 10000, "tokens_per_pair": 100, "sec_per_step": 1.5, "epochs": 3, "batch": 8}


def spellings(table):
    """How many ways the table types SENTENCE, and how many Armenian strings it can type as TYPED."""
    n, i = 1, 0
    s = SENTENCE
    while i < len(s):
        key = s[i:i + 2] if s[i:i + 2] in table else s[i]
        if key in table:
            n *= len({k.lower() for k in table[key]})
        i += len(key)
    inv = {}
    for hy, lat in table.items():
        if hy == hy.lower():
            for k in lat:
                inv.setdefault(k.lower(), set()).add(hy)
    best = [1] + [0] * len(TYPED)
    for j in range(1, len(TYPED) + 1):
        for L in (1, 2, 3):
            if j >= L:
                part = TYPED[j - L:j]
                best[j] += best[j - L] * (1 if part == " " else len(inv.get(part, ())))
    return n, best[-1], {k: sorted(v) for k, v in inv.items()}


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def by_hand():
    out = {}
    # YerevaNN (2016): 405 edits on a text of 36,694 characters; the converter they compare with: more than 2,500
    check("YerevaNN, %", round(100 * 405 / 36694, 1), 1.1)
    check("converter, %", round(100 * 2500 / 36694, 1), 6.8)
    # the run
    steps = RUN["pairs"] * RUN["epochs"] // RUN["batch"]
    hours = steps * RUN["sec_per_step"] / 3600
    mtok = RUN["pairs"] * RUN["tokens_per_pair"] * RUN["epochs"] / 1e6
    check("steps", steps, 3750)
    check("hours", round(hours, 2), 1.56)
    check("million tokens", mtok, 3.0)
    t4h = PRICE["colab_unit"] * PRICE["colab_t4_units"]
    check("Colab T4 per hour, $", round(t4h, 2), 0.12)
    cost = {"free Colab T4": 0.0, "Colab T4, pay as you go": hours * t4h, "RunPod L4": hours * PRICE["l4"],
            "RunPod RTX 4090": hours * PRICE["rtx4090"],
            "Together, managed": max(mtok * PRICE["together_lora"], PRICE["together_min"])}
    check("costs, $", [round(v, 2) for v in cost.values()], [0.0, 0.19, 1.08, 1.39, 4.0])
    check("Together before the minimum, $", round(mtok * PRICE["together_lora"], 2), 1.02)
    out["cost"] = cost
    # hosted against self-hosted: 330 tokens in, 30 out (assumptions)
    per = (330 * PRICE["luna_in"] + 30 * PRICE["luna_out"]) / 1e6
    check("one message, $ per million messages", round(per * 1e6, 2), 48.0)
    month = PRICE["l4"] * 730
    check("an L4 for a month, $", round(month), 504)
    check("break-even, million messages a month", round(month / per / 1e6, 1), 10.5)
    out["per_message"], out["l4_month"] = per, month
    # masks
    check("unmasked mean loss", (12 * 3.0 + 8 * 0.5) / 20, 2.0)
    check("share of the prompt, %", round(100 * 36 / 40), 90)
    # leak: 3 typed versions per sentence, a random 90/10 split of the 30,000 rows
    check("a test row has a sibling in training, %", round(100 * (1 - 0.1 ** 2)), 99)
    rng = np.random.default_rng(SEED)
    test = rng.random((200000, 3)) < 0.1
    sib = (~test).sum(1) > 0
    got = float((test & sib[:, None]).sum() / test.sum())
    check("the same, simulated", got, 0.99, 0.003)
    # loss against whole sentences, 40 tokens
    p40 = {p: (round(-math.log(p), 3), round(100 * p ** 40, 1)) for p in (0.90, 0.95, 0.99, 0.999)}
    check("p40", p40, {0.90: (0.105, 1.5), 0.95: (0.051, 12.9), 0.99: (0.01, 66.9), 0.999: (0.001, 96.1)})
    # CER
    key, got = "Ես տառը չեմ տեսնում", "Ես տարը չեմ թեսնում"
    check("key length", len(key), 19)
    check("edits", edit_distance(key, got), 2)
    check("CER, %", round(100 * 2 / 19, 1), 10.5)
    # noise of a small test set: 100 sentences, 60% against 70% right
    check("standard error at 100 sentences, points", round(100 * math.sqrt(0.6 * 0.4 / 100), 1), 4.9)
    # Ayb-0.5-0.8B's pretraining against the run above
    check("Ayb tokens over the run's tokens", round(26.2e9 / 3.0e6), 8733)
    n, back, inv = spellings(load_json("translit_hy_yerevann2016.json"))
    out["ways_to_type"], out["ways_to_read"] = n, back
    check("ways to type the sentence / to read what was typed", (n, back), (72, 10368))
    check("the product on the slide", 3 * 2 * 2 * 2 * 2 * 6 * 3 * 2 * 3 * 2, 10368)
    check("choices per typed letter", [len(inv[k]) for k in ("e", "s", "t", "r", "y", "a", "m", "n", "u")], [3, 2, 2, 2, 2, 1, 1, 1, 1])
    check("ch: as one letter, or c and h", len(inv["ch"]) + len(inv["c"]) * len(inv["h"]), 6)
    check("t, r in the table", (inv["t"], inv["r"]), (["թ", "տ"], ["ռ", "ր"]))
    return out


# ---------------------------------------------------------------- figures
def fig_checkpoint(log):
    fig, ax = canvas(5.2, 1.5)
    n, w = 12, 0.3
    for y, all_kept, label in ((0.95, True, "keep everything each block computed"),
                               (0.25, False, "keep only each block's input, recompute the inside when its turn comes")):
        ax.text(1.42, y + 0.4, label, va="center", fontsize=FS_S, color=INK)
        for i in range(n):
            rect(ax, 1.42 + i * w, y, w - 0.05, 0.28, T_ORANGE if all_kept else "white", ORANGE if all_kept else LIGHT)
            if not all_kept:
                rect(ax, 1.42 + i * w, y, 0.04, 0.28, ORANGE, ORANGE)
    ax.text(0.66, 1.09, "567 MB", ha="center", va="center", fontsize=11, fontweight="bold", color=RED)
    ax.text(0.66, 0.39, "18 MB", ha="center", va="center", fontsize=11, fontweight="bold", color=GREEN)
    ax.text(3.2, 0.08, "one box = one block of the model; orange = stays in memory", ha="center", va="center",
            fontsize=6.6, color=GREY)
    save(fig, "lora_checkpoint.pdf", log)


def fig_example(log):
    fig, ax = canvas(5.4, 1.85)
    lines = [([("<|im_start|>", 1), ("user", 1), ("\\n", 2)], 0),
             ([("Write this in Armenian script: " + TYPED, 0), ("<|im_end|>", 1), ("\\n", 2)], 0),
             ([("<|im_start|>", 1), ("assistant", 1), ("\\n", 2)], 0),
             ([("<think>", 1), ("\\n\\n", 2), ("</think>", 1), ("\\n\\n", 2)], 0),
             ([(SENTENCE + "։", 0), ("<|im_end|>", 1), ("\\n", 2)], 1)]
    r = fig.canvas.get_renderer()
    y = 1.68
    for parts, scored in lines:
        x = 0.12
        for t, kind in parts:
            c = {0: INK, 1: "#6A3D9A", 2: LIGHT}[kind]
            tx = ax.text(x, y, t, va="center", ha="left", fontsize=8, color=c, family=["DejaVu Sans Mono"])
            bb = tx.get_window_extent(r)
            wi = bb.width / fig.dpi
            if scored:
                ax.add_patch(plt.Rectangle((x - 0.01, y - 0.12), wi + 0.02, 0.24, facecolor=T_GREEN, edgecolor="none", zorder=0))
            x += wi + 0.03
        y -= 0.31
    ax.annotate("the template's\nheader and tags", (2.45, 1.05), fontsize=FS_S, color="#6A3D9A", va="center")
    ax.text(3.2, 0.44, "scored: the answer and its end mark", fontsize=FS_S, color=GREEN, va="center")
    ax.text(0.12, 0.12, "\\n is a line break. Shown on separate lines here; to the model it is one string.", fontsize=6.8,
            color=GREY, va="center")
    save(fig, "lora_example.pdf", log)


def fig_mask(log):
    fig, ax = canvas(5.4, 1.95)
    prompt = ["<|im_start|>", "user", "es", "tary", "chem", "tesnum", "<|im_end|>", "assistant"]
    ans = ["Ես", "տառը", "չեմ", "տեսնում", "։", "<|im_end|>"]
    x = 0.05
    for t in prompt:
        w = 0.8 if t.startswith("<|") else 0.58
        box(ax, x, 1.38, w, 0.3, t, fc=T_GREY, ec=LIGHT, fs=6.6)
        ax.text(x + w / 2, 1.28, "-100", ha="center", va="center", fontsize=6.4, color=GREY)
        x += w + 0.03
    ax.text(0.05, 1.83, "the prompt: read, not scored (label -100 = \"skip me\")", va="center", fontsize=FS_S, color=GREY)
    x = 0.95
    ax.text(0.95, 0.98, "the answer: every token is scored by  -ln p(token | everything before it)", va="center",
            fontsize=FS_S, color=GREEN)
    for t in ans:
        w = 0.8 if t.startswith("<|") else 0.68
        box(ax, x, 0.52, w, 0.3, t, fc=T_GREEN, ec=GREEN, fs=7)
        ax.text(x + w / 2, 0.41, "+ loss", ha="center", va="center", fontsize=6.4, color=GREEN)
        x += w + 0.03
    ax.text(2.7, 0.12, "words stand for tokens; a real tokenizer cuts them into smaller pieces", ha="center", va="center",
            fontsize=6.6, color=GREY)
    save(fig, "lora_mask.pdf", log)


def fig_maskloss(log):
    fig, ax = plt.subplots(figsize=(3.1, 1.65))
    ax.bar(range(12), [3.0] * 12, 0.8, color=LIGHT)
    ax.bar(range(12, 20), [0.5] * 8, 0.8, color=GREEN)
    ax.axhline(2.0, color=RED, ls="--", lw=1)
    ax.text(19.6, 2.13, "mean of all 20: 2.0", ha="right", fontsize=FS_S, color=RED)
    ax.text(5.5, 3.12, "12 prompt tokens, 3.0 each", ha="center", fontsize=FS_S, color=GREY)
    ax.text(15.5, 0.65, "8 answer tokens,\n0.5 each", ha="center", fontsize=FS_S, color=GREEN)
    ax.set_xticks([])
    ax.set_ylim(0, 3.6)
    ax.set_ylabel("loss of the token")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_maskloss.pdf", log)


def fig_variants(log):
    table = load_json("translit_hy_yerevann2016.json")
    from lora_lowrank_exp import romanize
    rng = np.random.default_rng(SEED)
    seen = []
    while len(seen) < 3:
        v = romanize(SENTENCE, table, rng)
        if v not in seen and "YE" not in v:
            seen.append(v)
    check("ը, չ and ծ in the table", (table["ը"], table["չ"], table["ծ"]),
          ({"y": 0.35, "@": 0.45, "e": 0.2}, {"4": 0.2, "ch": 0.7, "c": 0.1}, {"c": 0.3, "ts": 0.6, "&": 0.1}))
    fig, ax = canvas(5.3, 1.7)
    box(ax, 0.05, 0.7, 1.75, 0.42, SENTENCE, fc=T_BLUE, ec=BLUE, fs=FS + 0.5)
    ax.text(0.92, 1.25, "easy to collect", ha="center", va="center", fontsize=FS_S, color=GREY)
    for i, v in enumerate(seen):
        y = 1.22 - i * 0.52
        arrow(ax, (1.8, 0.91), (2.33, y + 0.18), GREY)
        box(ax, 2.35, y, 1.75, 0.38, v, fc=T_GREY, ec=LIGHT, fs=FS + 0.5)
    for i, (hy, first, rest) in enumerate((("ը", "@ 45%", "y 35%, e 20%"), ("չ", "ch 70%", "4 20%, c 10%"),
                                           ("ծ", "ts 60%", "c 30%, & 10%"))):
        y = 1.36 - i * 0.33
        ax.text(4.25, y, hy, fontsize=FS + 1, va="center")
        ax.text(4.48, y + 0.02, first, fontsize=FS_S, va="center")
        ax.text(4.48, y - 0.12, rest, fontsize=6.6, va="center", color=GREY)
    ax.text(4.25, 0.3, "how often each\nspelling is drawn", fontsize=FS_S, color=GREY, va="center")
    save(fig, "lora_variants.pdf", log)
    return seen


def fig_size(log):
    rows = [("one habit, GPT-2 (our demo)", 32, GREEN), ("chat style, LLaMa 65B (LIMA, 2023)", 1000, BLUE),
            ("Armenian search, mE5 (ATE-2, 2026)", 10000, BLUE), ("writing code, Llama 2 7B (2024)", 110000, ORANGE)]
    fig, ax = plt.subplots(figsize=(5.0, 1.6))
    y = np.arange(4)[::-1]
    b = ax.barh(y, [r[1] for r in rows], 0.58, color=[r[2] for r in rows])
    ax.bar_label(b, labels=["32", "1,000", "10,000", "about 110,000"], fontsize=FS, padding=3)
    ax.set_xscale("log")
    ax.set_xlim(8, 2e7)
    ax.set_xticks([10, 100, 1000, 10000, 100000, 1000000], ["10", "100", "1,000", "10,000", "100,000", "1 million"])
    ax.minorticks_off()
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("training examples (log scale)")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_size.pdf", log)


def fig_curve(log):
    fig, ax = plt.subplots(figsize=(2.9, 1.75))
    n = np.array([125, 250, 500, 1000, 2000])
    a, b = np.array([24, 18, 13.5, 10.1, 7.6]), np.array([15, 10.5, 9.0, 8.7, 8.6])
    ax.plot(n, a, "o-", color=RED, ms=4, lw=1.5)
    ax.plot(n, b, "s-", color=BLUE, ms=4, lw=1.5)
    ax.text(330, 19.5, "still falling:\nmore data will help", fontsize=FS_S, color=RED)
    ax.text(128, 3.2, "flat: more of the same\ndata will not", fontsize=FS_S, color=BLUE)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, [f"{v:,}" for v in n])
    ax.minorticks_off()
    ax.set_ylim(0, 27)
    ax.set_xlabel("training examples used")
    ax.set_ylabel("error on the test set, %")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_curve.pdf", log)


def fig_leak(log):
    fig, ax = canvas(5.4, 2.1)
    v = ["Es tar@ chem tesnum", "es tary chem tesnum", "Es tare 4em tesnum"]
    for x0, title, col in ((0.05, "type three versions, then split the rows", RED), (2.8, "split the sentences, then type", GREEN)):
        ax.text(x0 + 1.27, 2.0, title, ha="center", va="center", fontsize=FS, color=col)
    # wrong
    for i, t in enumerate(v):
        test = i == 1
        box(ax, 0.05 + (1.32 if test else 0), 1.46 - (0 if test else (i // 2) * 0.4), 1.24, 0.33, t, fc=T_RED if test else T_BLUE,
            ec=RED if test else BLUE, fs=6.8)
    ax.text(0.67, 0.86, "training", ha="center", va="center", fontsize=FS_S, color=BLUE)
    ax.text(1.99, 1.3, "test", ha="center", va="center", fontsize=FS_S, color=RED)
    ax.text(1.31, 0.42, "99% of the test rows have a twin in training.\nThe score measures memory.", ha="center", va="center",
            fontsize=FS_S, color=INK)
    ax.plot([2.7, 2.7], [0.15, 1.9], color=LIGHT, lw=0.8)
    # right
    for i, t in enumerate(v):
        box(ax, 2.8, 1.46 - i * 0.37, 1.24, 0.33, t, fc=T_BLUE, ec=BLUE, fs=6.8)
    for i, t in enumerate(["vaxy hander4 enq", "Vaghy handerch enk"]):
        box(ax, 4.12, 1.46 - i * 0.37, 1.24, 0.33, t, fc=T_GREEN, ec=GREEN, fs=6.8)
    ax.text(4.74, 0.95, "test: another sentence", ha="center", va="center", fontsize=FS_S, color=GREEN)
    ax.text(4.08, 0.42, "Every version of a sentence\nstays on one side.", ha="center", va="center", fontsize=FS_S, color=INK)
    save(fig, "lora_leak.pdf", log)


def fig_tokens(log):
    # Metric-AI/Ayb-0.5-0.8B model card (Nov 2026), "Tokens per word (Armenian Wikipedia)"
    rows = [("GPT-4o's (2024)", 2.88, LIGHT), ("Ayb-0.5 (2026)", 2.90, GREEN), ("Gemma 3 and 4", 4.39, ORANGE), ("Qwen3.5 (2026)", 5.51, RED)]
    check("Qwen3.5 over Ayb", round(5.51 / 2.90, 1), 1.9)
    fig, ax = plt.subplots(figsize=(2.9, 1.5))
    y = np.arange(4)[::-1]
    b = ax.barh(y, [r[1] for r in rows], 0.6, color=[r[2] for r in rows])
    ax.bar_label(b, fmt="%.2f", fontsize=FS_S, padding=2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 6.6)
    ax.set_xlabel("tokens per Armenian word")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_tokens.pdf", log)


def fig_cost(cost, log):
    fig, ax = plt.subplots(figsize=(3.3, 1.75))
    y = np.arange(len(cost))[::-1]
    b = ax.barh(y, list(cost.values()), 0.6, color=[GREEN, BLUE, BLUE, BLUE, ORANGE])
    ax.bar_label(b, labels=["$0"] + [f"${v:.2f}" for v in list(cost.values())[1:-1]] + ["$4.00 (minimum)"], fontsize=FS_S, padding=2)
    ax.set_yticks(y, list(cost))
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 8.6)
    ax.set_xlabel("dollars for one run")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_cost.pdf", log)


def fig_breakeven(per, month, log):
    fig, ax = plt.subplots(figsize=(3.2, 1.8))
    x = np.linspace(0, 16, 50)
    ax.plot(x, x * per * 1e6, color=BLUE, lw=1.8)
    ax.axhline(month, color=RED, lw=1.8)
    be = month / per / 1e6
    ax.plot([be], [month], "o", color=INK, ms=5)
    ax.annotate(f"{be:.1f} million", (be, month), (be - 0.3, month + 130), ha="center", fontsize=FS_S,
                arrowprops={"arrowstyle": "-", "lw": 0.6})
    ax.text(0.3, month + 22, "a rented L4, all month: $504", fontsize=FS_S, color=RED, va="bottom")
    ax.text(5.2, 110, "hosted: $48 per\nmillion messages", fontsize=FS_S, color=BLUE)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 800)
    ax.set_xlabel("messages per month, millions")
    ax.set_ylabel("dollars per month")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_breakeven.pdf", log)


def gpt2(log):
    G = load_json("lora_gpt2.json")
    check("trained weights", G["n_lora"], 294912)
    check("by hand: 12 x 8 x (768 + 2,304)", 12 * 8 * (768 + 2304), 294912)
    check("share, %", round(100 * G["n_lora"] / G["n_base"], 2), 0.24)
    check("step 0 equals the base", G["step0_gap"], 0.0)
    check("merge gap below 0.0002", G["merge_gap"] < 2e-4, True)
    check("Good question! before / after", (G["prefix_before"], G["prefix_after"]), (0, 20))
    strip = lambda s: s.replace(PREFIX, "").replace("<|endoftext|>", "").strip()
    trained = {a for _, a in TRAIN}
    ans = {q: strip(a) for q, a in G["after"].items()}
    copies = {q for q, a in ans.items() if a in trained}
    right = {"What is the capital of Italy?", "Who wrote Romeo and Juliet?", "What is the capital of Japan?"}
    check("right after", {q: ans[q] for q in right}, {"What is the capital of Italy?": "Rome.", "Who wrote Romeo and Juliet?":
          "William Shakespeare.", "What is the capital of Japan?": "Tokyo."})
    check("copied training answers", len(copies), 14)
    check("copies that are wrong", len(copies - right), 13)
    check("right before (Italy, Japan)", ["Rome" in G["before"]["What is the capital of Italy?"],
                                          "Tokyo" in G["before"]["What is the capital of Japan?"]], [True, True])
    last = float(np.mean(G["losses"][-10:]))
    check("loss of the first step and mean of the last ten", (round(G["losses"][0], 1), round(last, 2)), (4.7, 0.05))
    log.info(f"GPT-2: {len(copies)} of 20 copies, {len(right)} right; last-ten loss {last:.3f}")
    fig, ax = plt.subplots(figsize=(2.75, 1.6))
    L = np.array(G["losses"])
    ax.plot(np.arange(1, len(L) + 1), L, color=LIGHT, lw=0.8, label="each step")
    ax.plot(np.arange(10, len(L) + 1), np.convolve(L, np.ones(10) / 10, mode="valid"), color=BLUE, lw=1.5, label="mean of 10 steps")
    ax.legend(frameon=False, fontsize=FS_S, loc="upper right")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss on the answers")
    ax.set_ylim(0, 4.9)
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_loss.pdf", log)
    short = {"What is the capital of Italy?": "capital of Italy?", "How many wheels does a bicycle have?": "wheels on a bicycle?",
             "Who wrote Romeo and Juliet?": "wrote Romeo and Juliet?", "What is the largest planet?": "largest planet?",
             "Which animal barks?": "which animal barks?", "What do fish breathe with?": "fish breathe with?",
             "How many months are in a year?": "months in a year?", "What is the colour of snow?": "colour of snow?",
             "Which is the smallest continent?": "smallest continent?", "What do spiders spin?": "spiders spin?",
             "Who invented the telephone?": "invented the telephone?", "What is the freezing point of water?": "water freezes at?",
             "How many legs does a dog have?": "legs of a dog?", "What is the capital of Japan?": "capital of Japan?",
             "Which fruit is yellow and long?": "yellow, long fruit?", "What do caterpillars become?": "caterpillars become?",
             "How many strings does a violin have?": "strings of a violin?", "What is the hottest planet?": "hottest planet?",
             "Which ocean is the coldest?": "coldest ocean?", "What is the capital of Armenia?": "capital of Armenia?"}
    fig, ax = canvas(5.4, 2.3)
    w, h = 1.34, 0.42
    for i, q in enumerate(G["after"]):
        x, y = 0.02 + (i % 4) * w, 2.28 - (i // 4 + 1) * h
        fc, ec = (T_GREEN, GREEN) if q in right else (T_RED, RED) if q in copies else ("white", GREY)
        box(ax, x + 0.02, y + 0.02, w - 0.04, h - 0.05, "", fc=fc, ec=ec, r=0.03)
        ax.text(x + w / 2, y + 0.29, short[q], ha="center", va="center", fontsize=6.6, color=GREY)
        ax.text(x + w / 2, y + 0.13, ans[q].rstrip("."), ha="center", va="center", fontsize=7, color=INK)
    for x, fc, ec, t in ((0.1, T_GREEN, GREEN, "right: 3"), (1.05, T_RED, RED, "wrong, and word for word an answer from the training set: 13"),
                         (4.35, "white", GREY, "wrong: 4")):
        rect(ax, x, 0.03, 0.12, 0.12, fc, ec)
        ax.text(x + 0.17, 0.09, t, va="center", fontsize=6.8)
    save(fig, "lora_answers.pdf", log)
    return {"copies": len(copies), "right": len(right), "last_ten_loss": last}


def fig_overfit(log):
    fig, ax = plt.subplots(figsize=(3.1, 1.75))
    x = np.linspace(0, 6, 120)
    tr = 2.4 * np.exp(-0.75 * x) + 0.05
    va = 2.3 * np.exp(-1.0 * x) + 0.45 + 0.13 * np.maximum(x - 1, 0) ** 1.15
    k = int(va.argmin())
    ax.plot(x, tr, color=BLUE, lw=1.6)
    ax.plot(x, va, color=RED, lw=1.6)
    ax.axvline(x[k], color=GREEN, ls="--", lw=1)
    ax.text(x[k] + 0.1, 2.3, "keep this checkpoint", fontsize=FS_S, color=GREEN)
    ax.text(5.95, va[-1] + 0.12, "validation", ha="right", fontsize=FS_S, color=RED)
    ax.text(5.95, 0.2, "training", ha="right", fontsize=FS_S, color=BLUE)
    ax.set_ylim(0, 2.6)
    ax.set_xlabel("epochs")
    ax.set_ylabel("loss")
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "lora_overfit.pdf", log)


def fig_p40(log):
    ps = [0.90, 0.95, 0.99, 0.999]
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 1.55))
    for ax, v, c, t, f in ((axs[0], [-math.log(p) for p in ps], GREY, "mean loss per token", "%.3f"),
                           (axs[1], [100 * p ** 40 for p in ps], BLUE, "whole 40-token answers right, %", "%.1f")):
        b = ax.bar(range(4), v, 0.6, color=c)
        ax.bar_label(b, fmt=f, fontsize=FS_S, padding=1)
        ax.set_xticks(range(4), [str(p) for p in ps])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylim(0, max(v) * 1.2)
        ax.set_title(t, fontsize=FS)
        ax.set_xlabel("probability of the right token")
        clean(ax)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    save(fig, "lora_p40.pdf", log)


def fig_cer(log):
    key, got = "Ես տառը չեմ տեսնում", "Ես տարը չեմ թեսնում"
    fig, ax = canvas(5.4, 1.25)
    w = 0.24
    ax.text(0.68, 0.98, "the key", ha="right", va="center", fontsize=FS_S, color=GREY)
    ax.text(0.68, 0.6, "the model", ha="right", va="center", fontsize=FS_S, color=GREY)
    for i, (a, b) in enumerate(zip(key, got)):
        x = 0.76 + i * w
        bad = a != b
        for y, c in ((0.84, a), (0.46, b)):
            box(ax, x, y, w - 0.02, 0.3, "" if c == " " else c, fc=T_RED if bad else ("white" if c != " " else T_GREY),
                ec=RED if bad else LIGHT, fs=9, r=0.02)
    ax.text(2.7, 0.18, "2 wrong characters / 19 characters in the key (spaces count) = 10.5%", ha="center", va="center", fontsize=FS)
    save(fig, "lora_cer.pdf", log)


def fig_forget(log):
    F, L = load_json("lora_lowrank_full.json"), load_json("lora_lowrank_lora_r8.json")
    mrr = lambda r: float(np.mean([1 / x for x in r]))
    r1 = lambda r: sum(x == 1 for x in r) / len(r)
    out = {}
    for k in ("test", "control_hy", "control_en"):
        check(f"{k}: the two runs start from the same place", F["ranks_before"][k], L["ranks_before"][k])
        out[k] = {n: {"recall1": r1(r), "mrr": mrr(r), "right": sum(x == 1 for x in r), "n": len(r)}
                  for n, r in (("before", F["ranks_before"][k]), ("full", F["ranks_after"][k]), ("lora", L["ranks_after"][k]))}
        rng = np.random.default_rng(SEED)
        inv = {n: 1 / np.array(r) for n, r in (("before", F["ranks_before"][k]), ("full", F["ranks_after"][k]), ("lora", L["ranks_after"][k]))}
        for a, b in (("full", "before"), ("lora", "before"), ("lora", "full")):     # paired bootstrap over the questions
            d = inv[a] - inv[b]
            bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            out[k][f"{a} minus {b}"] = [float(d.mean()), *(float(x) for x in np.percentile(bs, [2.5, 97.5]))]
        log.info(f"{k}: " + ", ".join(f"{n} r@1 {v['recall1']:.3f} mrr {v['mrr']:.3f}" for n, v in out[k].items() if isinstance(v, dict)))
        log.info(f"{k}: differences with 95% intervals " + str({n: [round(x, 3) for x in v] for n, v in out[k].items() if isinstance(v, list)}))
    check("mean reciprocal rank x 100", [[round(100 * out[k][n]["mrr"]) for n in ("before", "full", "lora")] for k in out],
          [[38, 86, 84], [23, 15, 15], [43, 28, 26]])
    for k in ("control_hy", "control_en"):
        check(f"{k}: both drops exclude zero", [out[k][f"{a} minus before"][2] < 0 for a in ("full", "lora")], [True, True])
        check(f"{k}: LoRA against full includes zero", out[k]["lora minus full"][1] < 0 < out[k]["lora minus full"][2], True)
    fig, axs = plt.subplots(1, 3, figsize=(5.2, 1.4))
    for ax, k, t in zip(axs, out, ("trained on: typed Latin\nto Armenian script", "never trained on:\nArmenian, next sentence",
                                   "never trained on:\nEnglish, next sentence")):
        v = [100 * out[k][n]["mrr"] for n in ("before", "full", "lora")]
        b = ax.bar(range(3), v, 0.62, color=[LIGHT, BLUE, RED])
        ax.bar_label(b, fmt="%.0f", fontsize=FS_S, padding=1)
        ax.set_xticks(range(3), ["before", "full", "LoRA r8"])
        ax.set_ylim(0, 112)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(t, fontsize=FS_S)
        clean(ax)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "lora_forget.pdf", log)
    return out


def main():
    log = setup_logging("lora_practice_figs")
    t0 = time.time()
    H = by_hand()
    log.info(f"by hand: the sentence can be typed {H['ways_to_type']} ways; '{TYPED}' can be read {H['ways_to_read']} ways")
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    jobs = {"checkpoint": lambda: fig_checkpoint(log), "example": lambda: fig_example(log), "mask": lambda: fig_mask(log),
            "maskloss": lambda: fig_maskloss(log), "variants": lambda: fig_variants(log), "size": lambda: fig_size(log),
            "curve": lambda: fig_curve(log), "leak": lambda: fig_leak(log), "tokens": lambda: fig_tokens(log),
            "cost": lambda: fig_cost(H["cost"], log), "breakeven": lambda: fig_breakeven(H["per_message"], H["l4_month"], log),
            "gpt2": lambda: gpt2(log), "overfit": lambda: fig_overfit(log), "p40": lambda: fig_p40(log),
            "cer": lambda: fig_cer(log), "forget": lambda: fig_forget(log)}
    R = {"date": time.strftime("%Y-%m-%d"), "by_hand": H, "prices_read_2026_12_22": PRICE, "run_assumptions": RUN}
    for k, f in jobs.items():
        if not only or k in only:
            R[k] = f()
    if not only:
        R = {k: v for k, v in R.items() if v is not None}
        (RESULTS / "lora_practice_figs.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
