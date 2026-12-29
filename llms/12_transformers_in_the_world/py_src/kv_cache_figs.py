"""Figures for the KV cache section of LLM-6 "Transformers in the world"
(llms/12_transformers_in_the_world/LLM6_transformers_in_the_world.tex), added 2026-12-29.

Three kinds of numbers:
  toy       LLM-4's matrix toy (fluffy, blue, creature; d_k = 2), recomputed and checked here
  measured  GPT-2 small on this laptop (--gpt2): one new token with and without a cache, the same
            text both ways, and what happens to the stored keys when a sentence is added at the
            bottom or at the top -> results/kv_cache_gpt2.json
  recorded  the prompt caching run of the API notebook (llms/02_decoding/04_llm_api.ipynb, 2026-11-06)

Generates into llms/12_transformers_in_the_world/fig/:
  kv_loop.pdf      -- the naive writing loop on the map's prompt: which tokens are computed again
  kv_rows.pdf      -- LLM-4's toy before and after "creature" arrives, with and without the causal mask
  kv_layers.pdf    -- why old vectors stay final in every layer: arrows only go up and to the right
  kv_new_row.pdf   -- the new token's work: one query against the kept keys, then the kept values
  kv_timing.pdf    -- measured milliseconds for one new token against the length of the text so far
  kv_requests.pdf  -- the three kinds of request of 6 November: computed, reused, computed again

Run:
  ./ma/.venv/Scripts/python.exe llms/12_transformers_in_the_world/py_src/kv_cache_figs.py --gpt2   # once (~1 min)
  ./ma/.venv/Scripts/python.exe llms/12_transformers_in_the_world/py_src/kv_cache_figs.py          # figures (~5 s)
"""
import json
import logging
import sys
import time

import numpy as np
from matplotlib.patches import Rectangle

import head_figs as hf
from head_figs import (ARMBLUE, ARMRED, CH, FIG, GREEN, GREY, INK, LIGHT, RESULTS, ROOT, TINT_BLUE,
                       TINT_GREEN, TINT_RED, arrow, canvas, clean, plt, rbox, save)

GPT2_JSON = RESULTS / "kv_cache_gpt2.json"
NUMBERS_TEX = CH / "LLM6_kv_numbers.tex"                          # the measured numbers the slides print
DECODING_PDF = CH.parent / "02_decoding" / "03_decoding.pdf"      # the prompt of the November run
MAP_PROMPT = "The cat sat on the"
LENGTHS = [32, 64, 128, 256, 384, 512, 640, 768, 896, 1000]
GEN_PROMPT, GEN_NEW = 200, 40
KEYS_PROMPT = 300
TOP_SENTENCE = "Today is 7 November 2026. "
BOTTOM_SENTENCE = " What is greedy decoding?"

# recorded on 2026-11-06, llms/02_decoding/04_llm_api.ipynb, section 7: (label, prompt tokens, cached tokens)
NOVEMBER = [("request 1", 3309, 0), ("requests 2, 3: same beginning", 3310, 3200),
            ("request 4: one sentence on top", 3318, 0)]
CACHE_STEP = 128                                   # OpenAI rounds cached_tokens down to a multiple of 128

# LLM-4's matrix toy (py_src/attention_figs.py, W_Q2 / W_K2 / W_V)
WORDS = ["fluffy", "blue", "creature"]
X = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 2]], float)
W_Q = np.array([[0.5, 0, 0, 1], [0, 0.5, 0.5, 0.5]])
W_K = np.array([[1, 0, 0, 0], [0, 0.5, 0.5, -0.5]])
W_V = np.diag([0, 1, 1, 1]).astype(float)

# every toy number a slide prints
QUOTED = {
    "causal_before": [[1, 0], [0.5, 0.5]],
    "causal_after": [[1, 0, 0], [0.5, 0.5, 0], [0.48, 0.48, 0.04]],
    "open_before": [[0.5, 0.5], [0.5, 0.5]],
    "open_after": [[0.41, 0.41, 0.17], [0.41, 0.41, 0.17], [0.48, 0.48, 0.04]],
    "scores_creature": [1.77, 1.77, -0.71],
    "out_creature": [0, 0.48, 0.48, 0.08],
    "loop_naive": 26, "loop_cached": 8,
}


def check(name, got, want, digits=2):
    got, want = np.asarray(got, float), np.asarray(want, float)
    if got.shape != want.shape or not np.allclose(np.round(got, digits), want, atol=0.5 * 10 ** -digits):
        raise AssertionError(f"{name}: the slide says {want.tolist()}, the code gives {np.round(got, 4).tolist()}")


# ----------------------------------------------------------------------------- the toy
def weights(Q, K, causal):
    scores = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        scores = np.where(np.triu(np.ones_like(scores), k=1) == 1, -np.inf, scores)
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def toy():
    Q, K, V = X @ W_Q.T, X @ W_K.T, X @ W_V.T
    T = {"Q": Q, "K": K, "V": V}
    for name, causal in (("causal", True), ("open", False)):
        T[f"{name}_before"] = weights(Q[:2], K[:2], causal)
        T[f"{name}_after"] = weights(Q, K, causal)
        for when in ("before", "after"):
            check(f"toy {name}_{when}", T[f"{name}_{when}"], QUOTED[f"{name}_{when}"])

    # the slide's code: the first two words are in the cache, creature is the new row
    K_cache, V_cache = K[:2], V[:2]
    q, k, v = X[2:] @ W_Q.T, X[2:] @ W_K.T, X[2:] @ W_V.T
    K_cache, V_cache = np.vstack([K_cache, k]), np.vstack([V_cache, v])
    scores = q @ K_cache.T / np.sqrt(2)
    w = np.exp(scores - scores.max())
    w /= w.sum()
    out = w @ V_cache
    check("creature's scores", scores[0], QUOTED["scores_creature"])
    check("creature's output", out[0], QUOTED["out_creature"])
    if not np.allclose(out[0], (T["causal_after"] @ V)[2]):
        raise AssertionError("one row with a cache differs from the full masked pass")
    T["scores"], T["w"], T["out"] = scores[0], w[0], out[0]
    return T


def loop_counts(prompt, new):
    """Token-vectors pushed through the layers to write `new` tokens after `prompt` tokens."""
    naive = sum(prompt + i for i in range(new))
    cached = prompt + (new - 1)
    return naive, cached


# ----------------------------------------------------------------------------- GPT-2 (only --gpt2)
def compute_gpt2(log):
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the local copy only, never a download
    import torch
    from pypdf import PdfReader
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    torch.set_num_threads(2)                           # 4 threads stall whenever something else runs
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    log.info(f"GPT-2 loaded, {time.time() - t0:.0f}s elapsed")

    text = "\n".join(p.extract_text() for p in PdfReader(DECODING_PDF).pages[:25])
    ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids
    if ids.shape[1] < max(LENGTHS):
        raise ValueError(f"the prompt has only {ids.shape[1]} tokens")
    R = {"threads": 2, "text": "03_decoding.pdf, pages 1-25", "date": time.strftime("%Y-%m-%d")}

    def full_pass(n):
        return model(ids[:, :n], use_cache=False, logits_to_keep=1).logits[0, -1]

    with torch.no_grad():
        # 1. the map's prompt, greedy: the tokens the loop figure shows
        cur, words = tok(MAP_PROMPT, return_tensors="pt").input_ids, []
        for _ in range(4):
            nxt = model(cur, use_cache=False).logits[0, -1].argmax()
            words.append(tok.decode(nxt))
            cur = torch.cat([cur, nxt.view(1, 1)], dim=1)
        R["map_greedy"] = words

        # 2. one new token at different lengths, the fastest of several runs
        R["timing"] = []
        for i, n in enumerate(LENGTHS, 1):
            no_cache = []
            for _ in range(4):
                t = time.perf_counter()
                a = full_pass(n)
                no_cache.append(time.perf_counter() - t)
            cache = DynamicCache()
            model(ids[:, :n - 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
            with_cache = []
            for _ in range(8):
                t = time.perf_counter()
                b = model(ids[:, n - 1:n], past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
                with_cache.append(time.perf_counter() - t)
                cache.crop(-1)
            gap = float((a - b).abs().max())
            if int(a.argmax()) != int(b.argmax()) or gap > 0.01:
                raise AssertionError(f"n = {n}: the cached pass gives other logits (largest gap {gap})")
            R["timing"].append({"n": n, "no_cache_ms": min(no_cache) * 1e3, "cache_ms": min(with_cache) * 1e3,
                                "largest_logit_gap": gap})
            log.info(f"{i}/{len(LENGTHS)} n = {n}: {min(no_cache) * 1e3:.0f} ms without, "
                     f"{min(with_cache) * 1e3:.0f} ms with a cache, {time.time() - t0:.0f}s elapsed")

        # 3. the same 40 tokens written both ways
        start = ids[:, :GEN_PROMPT]
        t = time.perf_counter()
        cur = start
        for _ in range(GEN_NEW):
            nxt = model(cur, use_cache=False, logits_to_keep=1).logits[0, -1].argmax().view(1, 1)
            cur = torch.cat([cur, nxt], dim=1)
        naive_s, naive_ids = time.perf_counter() - t, cur[0, GEN_PROMPT:].tolist()
        t = time.perf_counter()
        cache, feed, cached_ids = DynamicCache(), start, []
        for _ in range(GEN_NEW):
            nxt = model(feed, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].argmax()
            cached_ids.append(int(nxt))
            feed = nxt.view(1, 1)
        cached_s = time.perf_counter() - t
        if naive_ids != cached_ids:
            raise AssertionError("the text with a cache differs from the text without one")
        R["generate"] = {"prompt": GEN_PROMPT, "new": GEN_NEW, "naive_s": naive_s, "cached_s": cached_s,
                         "naive_vectors": loop_counts(GEN_PROMPT, GEN_NEW)[0],
                         "cached_vectors": loop_counts(GEN_PROMPT, GEN_NEW)[1], "same_text": True}
        log.info(f"{GEN_NEW} tokens after {GEN_PROMPT}: {naive_s:.1f} s without, {cached_s:.1f} s with a cache")

        # 4. a sentence at the bottom, a sentence at the top: do the stored keys and values survive?
        def stored(token_ids):
            c = DynamicCache()
            model(token_ids, past_key_values=c, use_cache=True, logits_to_keep=1)
            return [(l.keys[0], l.values[0]) for l in c.layers]            # heads x tokens x 64

        base = ids[:, :KEYS_PROMPT]
        top = tok(TOP_SENTENCE.strip(), return_tensors="pt").input_ids
        bottom = tok(BOTTOM_SENTENCE, return_tensors="pt").input_ids
        before = stored(base)
        after_bottom = stored(torch.cat([base, bottom], dim=1))
        after_top = stored(torch.cat([top, base], dim=1))
        shift = top.shape[1]

        def change(a, b):
            """Per token: how far the stored vector moved, relative to its own length (all heads together)."""
            return ((a - b).pow(2).sum(dim=(0, 2)).sqrt() / a.pow(2).sum(dim=(0, 2)).sqrt())

        same, moved = [], []
        for (k0, v0), (k1, v1), (k2, v2) in zip(before, after_bottom, after_top):
            same.append(max(float(change(k0, k1[:, :KEYS_PROMPT]).max()), float(change(v0, v1[:, :KEYS_PROMPT]).max())))
            moved.append(change(k0, k2[:, shift:]))
        moved = torch.stack(moved)                                         # layers x tokens
        R["prefix"] = {"tokens": KEYS_PROMPT, "top_tokens": shift, "bottom_tokens": int(bottom.shape[1]),
                       "bottom_largest_change": max(same),
                       "top_smallest_change": float(moved.min()), "top_median_change": float(moved.median()),
                       "top_share_changed_over_1pct": float((moved > 0.01).float().mean())}
        log.info(f"keys and values: {R['prefix']}")

    RESULTS.mkdir(exist_ok=True)
    GPT2_JSON.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info(f"wrote {GPT2_JSON.name}, {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- figures
def fig_loop(R, log):
    prompt = MAP_PROMPT.split()
    written = [w.strip() for w in R["map_greedy"]]
    read = prompt + written[:3]
    naive, cached = loop_counts(len(prompt), 4)
    if (naive, cached) != (QUOTED["loop_naive"], QUOTED["loop_cached"]):
        raise AssertionError(f"loop counts {naive}, {cached}")
    H, cw, ch, x0, y0 = 1.72, 0.44, 0.27, 0.62, 1.24
    fig, ax = canvas(H)
    for j, w in enumerate(read):
        ax.text(x0 + (j + 0.5) * cw, y0 + ch + 0.09, w, ha="center", va="bottom", fontsize=7,
                color=INK if j < len(prompt) else ARMBLUE)
    ax.text(x0 + len(read) * cw + 0.2, y0 + ch + 0.09, "writes", ha="left", va="bottom", fontsize=7, color=GREY)
    ax.text(5.42, y0 + ch + 0.09, "computed", ha="right", va="bottom", fontsize=7, color=GREY)
    for i in range(4):
        y = y0 - i * (ch + 0.04)
        n = len(prompt) + i
        ax.text(x0 - 0.08, y + ch / 2, f"pass {i + 1}", ha="right", va="center", fontsize=7, color=INK)
        for j in range(n):
            new = i == 0 or j == n - 1
            ax.add_patch(Rectangle((x0 + j * cw, y), cw - 0.03, ch, facecolor=TINT_BLUE if new else TINT_RED,
                                   edgecolor=ARMBLUE if new else ARMRED, lw=0.5))
            ax.text(x0 + (j + 0.5) * cw - 0.015, y + ch / 2, "new" if new else "again", ha="center", va="center",
                    fontsize=6.5, color=ARMBLUE if new else ARMRED)
        ax.text(x0 + len(read) * cw + 0.2, y + ch / 2, written[i], ha="left", va="center", fontsize=7.5,
                color=ARMBLUE, fontweight="bold")
        ax.text(5.42, y + ch / 2, f"{n}", ha="right", va="center", fontsize=7.5, color=INK)
    ax.text(5.42, 0.11, f"computed: 5 + 6 + 7 + 8 = {naive}      new: 5 + 1 + 1 + 1 = {cached}", ha="right", va="center",
            fontsize=7.5, color=INK)
    save(fig, "kv_loop.pdf", log)


def grid(ax, x, y, A, causal, frames, cell=0.34, first=False):
    """One weight grid; frames = colour of the frame around each row."""
    n = len(A)
    for j in range(n):
        ax.text(x + (j + 0.5) * cell, y + n * cell + 0.05, WORDS[j], ha="center", va="bottom", fontsize=6.5,
                color=INK)
    for i in range(n):
        yy = y + (n - 1 - i) * cell
        if first:
            ax.text(x - 0.06, yy + cell / 2, WORDS[i], ha="right", va="center", fontsize=6.5, color=INK)
        for j in range(n):
            hidden = causal and j > i
            a = A[i][j]
            shade = "#FFFFFF" if hidden else plt.matplotlib.colors.to_hex(
                (1 - 0.55 * a) * np.ones(3) + 0.55 * a * np.array([0, 0.2, 0.63]))
            ax.add_patch(Rectangle((x + j * cell, yy), cell, cell, facecolor=shade, edgecolor=LIGHT, lw=0.5))
            if not hidden:
                ax.text(x + (j + 0.5) * cell, yy + cell / 2, f"{a:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if a > 0.75 else INK)
        if frames[i]:
            ax.add_patch(Rectangle((x, yy + 0.012), (i + 1 if causal else n) * cell, cell - 0.024, facecolor="none",
                                   edgecolor=frames[i], lw=1.5, zorder=5))


def fig_rows(T, log):
    fig, ax = canvas(1.80)
    y = 0.36
    for x0, name, causal, title, colour, verdict in (
            (0.50, "causal", True, "with the causal mask", GREEN, "old rows: unchanged"),
            (3.12, "open", False, "without a mask", ARMRED, "old rows: all changed")):
        ax.text(x0 + 1.05, 1.70, title, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
        grid(ax, x0, y + 0.17, T[f"{name}_before"], causal, [None, None], first=x0 < 1)
        arrow(ax, (x0 + 0.74, y + 0.51), (x0 + 1.18, y + 0.51), color=GREY)
        ax.text(x0 + 0.96, y + 0.56, "+ creature", ha="center", va="bottom", fontsize=6.5, color=GREY)
        grid(ax, x0 + 1.24, y, T[f"{name}_after"], causal, [colour, colour, ARMBLUE])
        ax.text(x0 + 1.75, 0.25, verdict, ha="center", va="center", fontsize=7.5, color=colour)
        ax.text(x0 + 1.75, 0.08, "blue frame: the new row", ha="center", va="center", fontsize=6.5, color=ARMBLUE)
    save(fig, "kv_rows.pdf", log)


def fig_layers(log):
    """Columns = tokens, rows = layers. A cell reads itself and the cells to its left, one layer below."""
    fig, ax = canvas(2.15, 2.75)
    xs, w, h = [0.62, 1.32, 2.02], 0.62, 0.24
    rows = [("vectors in", 0.10), ("layer 1", 0.66), ("layer 2", 1.22), ("layer 12", 1.78)]
    for r, (label, y) in enumerate(rows):
        ax.text(0.56, y + h / 2, label, ha="right", va="center", fontsize=7, color=GREY)
        for j, word in enumerate(WORDS):
            new = j == 2
            rbox(ax, xs[j], y, w, h, TINT_BLUE if new else TINT_GREEN, ARMBLUE if new else GREEN)
            ax.text(xs[j] + w / 2, y + h / 2, word if r == 0 else ("new" if new else "as before"), ha="center",
                    va="center", fontsize=7, color=ARMBLUE if new else GREEN)
        if r == 0:
            continue
        below = rows[r - 1][1] + h
        for j in range(3):
            for i in range(j + 1):
                arrow(ax, (xs[i] + w / 2 + 0.08 * (j - i), below + 0.02), (xs[j] + w / 2 - 0.08 * (j - i), y - 0.02),
                      color=ARMBLUE if j == 2 else GREEN, lw=0.7)
    for x in xs:                                                     # layers 3 to 11 are left out
        ax.text(x + w / 2 - 0.2, 1.22 + h + 0.16, "...", ha="center", va="center", fontsize=8, color=GREY)
    save(fig, "kv_layers.pdf", log)


def fig_new_row(T, log):
    fig, ax = canvas(1.78)
    xs, cw, ch = [1.42, 2.42, 3.42], 0.94, 0.25
    fmt = lambda v: "(" + ", ".join(f"{a:g}" for a in v) + ")"
    rows = [("key", [fmt(k) for k in T["K"]], True),
            (r"$\mathbf{q}\cdot\mathbf{k}\,/\,\sqrt{2}$", [f"{s:.2f}" for s in T["scores"]], False),
            ("weight", [f"{w:.2f}" for w in T["w"]], False),
            ("value", [fmt(v) for v in T["V"]], True)]
    for x, w in zip(xs, WORDS):
        ax.text(x + cw / 2, 1.58, w, ha="center", va="center", fontsize=8, color=INK, fontweight="bold")
    for i, (label, cells, stored) in enumerate(rows):
        y = 1.18 - i * (ch + 0.06)
        ax.text(1.34, y + ch / 2, label, ha="right", va="center", fontsize=7.5, color=INK)
        for j, c in enumerate(cells):
            kept = stored and j < 2
            rbox(ax, xs[j], y, cw, ch, TINT_GREEN if kept else TINT_BLUE, GREEN if kept else ARMBLUE)
            ax.text(xs[j] + cw / 2, y + ch / 2, c, ha="center", va="center", fontsize=7.5, color=INK)
    ax.text(0.05, 1.58, r"creature asks: $\mathbf{q}=(2,\ 1)$", ha="left", va="center", fontsize=7.5, color=ARMBLUE)
    y_out = 1.18 - 3 * (ch + 0.06) + ch / 2
    arrow(ax, (xs[2] + cw + 0.03, y_out), (4.60, y_out), color=GREY)
    ax.text(5.03, y_out + 0.14, "output", ha="center", va="bottom", fontsize=7, color=GREY)
    ax.text(5.03, y_out, "(0, .48, .48, .08)", ha="center", va="center", fontsize=6.8, color=ARMBLUE)
    ax.add_patch(Rectangle((1.42, 0.05), 0.14, 0.10, facecolor=TINT_GREEN, edgecolor=GREEN, lw=0.6))
    ax.text(1.62, 0.10, "kept from earlier passes", ha="left", va="center", fontsize=7, color=GREEN)
    ax.add_patch(Rectangle((3.42, 0.05), 0.14, 0.10, facecolor=TINT_BLUE, edgecolor=ARMBLUE, lw=0.6))
    ax.text(3.62, 0.10, "computed now", ha="left", va="center", fontsize=7, color=ARMBLUE)
    save(fig, "kv_new_row.pdf", log)


def fig_timing(R, log):
    t = R["timing"]
    n = [r["n"] for r in t]
    fig, ax = plt.subplots(figsize=(3.3, 2.05))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.19, top=0.95)
    # label: which point it hangs on, its offset in points; last: the offset of the final value
    for key, colour, label, at, offset, last in (
            ("no_cache_ms", ARMRED, "compute everything again", 5, (4, -13), (0, -12)),
            ("cache_ms", ARMBLUE, "KV cache", 5, (-4, 7), (0, 5))):
        y = [r[key] for r in t]
        ax.plot(n, y, "-o", color=colour, lw=1.4, ms=3)
        ax.annotate(f"{y[-1]:.0f} ms", (n[-1], y[-1]), xytext=last, textcoords="offset points", ha="right",
                    fontsize=7, color=colour)
        ax.annotate(label, (n[at], y[at]), xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] > 0 else "right", fontsize=7, color=colour)
    ax.set_xlabel("tokens in the text so far")
    ax.set_ylabel("ms for one new token")
    ax.set_xlim(0, 1040)
    ax.set_ylim(0, max(r["no_cache_ms"] for r in t) * 1.15)
    clean(ax)
    save(fig, "kv_timing.pdf", log)


def fig_requests(log):
    fig, ax = canvas(1.42)
    x0, scale, h = 1.72, 3.45 / 3318, 0.25
    for i, (label, prompt, cached) in enumerate(NOVEMBER):
        if cached % CACHE_STEP:
            raise AssertionError(f"{cached} is not a multiple of {CACHE_STEP}")
        y = 1.06 - i * 0.37
        ax.text(x0 - 0.07, y + h / 2, label, ha="right", va="center", fontsize=7, color=INK)
        if cached:
            ax.add_patch(Rectangle((x0, y), cached * scale, h, facecolor=TINT_GREEN, edgecolor=GREEN, lw=0.6))
            ax.text(x0 + cached * scale / 2, y + h / 2, f"{cached:,} reported as reused", ha="center",
                    va="center", fontsize=7, color=GREEN)
            ax.add_patch(Rectangle((x0 + cached * scale, y), (prompt - cached) * scale, h, facecolor=ARMBLUE, lw=0))
            ax.text(x0 + prompt * scale + 0.04, y + h / 2, f"{prompt - cached}", ha="left", va="center", fontsize=7,
                    color=ARMBLUE)
        else:
            top = i == 2
            ax.add_patch(Rectangle((x0, y), prompt * scale, h, facecolor=TINT_RED if top else TINT_BLUE,
                                   edgecolor=ARMRED if top else ARMBLUE, lw=0.6))
            if top:
                ax.add_patch(Rectangle((x0, y - 0.03), 0.05, h + 0.06, facecolor=ARMRED, lw=0))
            ax.text(x0 + prompt * scale / 2, y + h / 2, f"{prompt:,} computed" + (" again" if top else ""), ha="center",
                    va="center", fontsize=7, color=ARMRED if top else ARMBLUE)
    ax.text(x0, 0.10, "the new sentence (red mark) changes the past of every token after it", ha="left", va="center",
            fontsize=7, color=ARMRED)
    save(fig, "kv_requests.pdf", log)


def write_numbers(R, log):
    """The slides \\input this file, so a new measurement only needs a recompile."""
    last, gen, prefix = R["timing"][-1], R["generate"], R["prefix"]
    if last["n"] != 1000 or not gen["same_text"] or prefix["top_share_changed_over_1pct"] != 1.0:
        raise AssertionError("the slides' wording no longer fits the measurement")
    if prefix["bottom_largest_change"] > 1e-4 or (gen["naive_vectors"], gen["cached_vectors"]) != (8780, 239):
        raise AssertionError(f"the slides quote other numbers: {prefix}, {gen}")
    numbers = {"kvNaiveMs": f"{last['no_cache_ms']:.0f}", "kvCacheMs": f"{last['cache_ms']:.0f}",
               "kvGenNaive": f"{gen['naive_s']:.1f}", "kvGenCache": f"{gen['cached_s']:.1f}",
               "kvTopMedian": f"{100 * prefix['top_median_change']:.0f}"}
    lines = [f"% written by py_src/kv_cache_figs.py from results/{GPT2_JSON.name} ({R['date']}); do not edit"]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in numbers.items()]
    NUMBERS_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"wrote {NUMBERS_TEX.name}: {numbers}")


def main():
    log = hf.setup_logging()
    log.addHandler(logging.FileHandler(ROOT / "logs" / "kv_cache_figs.log", encoding="utf-8"))
    t0 = time.time()
    if "--gpt2" in sys.argv[1:]:
        compute_gpt2(log)
        return
    if not GPT2_JSON.exists():
        raise FileNotFoundError(f"{GPT2_JSON} is missing: run with --gpt2 once")
    R = json.loads(GPT2_JSON.read_text(encoding="utf-8"))
    FIG.mkdir(exist_ok=True)
    T = toy()
    fig_loop(R, log)
    fig_rows(T, log)
    fig_layers(log)
    fig_new_row(T, log)
    fig_timing(R, log)
    fig_requests(log)
    write_numbers(R, log)
    log.info(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
