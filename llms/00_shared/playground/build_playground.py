"""Builds transformer_playground.html: six interactive figures for LLM-3 to LLM-6, in one standalone file.

The page is playground_template.html with three things put into it:
  - gpt2_heads.json: attention weights of all 144 heads of GPT-2 small on four short sentences, and
    GPT-2's own continuation of "The cat sat on the" (written once by --gpt2);
  - the random vectors of figure 3 (why sqrt(d_k)), computed here with numpy, seed 509. The first 64
    numbers are the ones behind LLM-4's slide "The fix: divide by sqrt(d_k)", so page and slide agree;
  - the fonts in fonts/ (written once by --fonts from TeX Live's Latin Modern, the slides' typeface).

The page checks its own numbers against the slides every time it opens (selfCheck in the template).
This script checks the GPT-2 weights against the numbers printed in LLM-5 and stops if one is off.

Run:
  ./ma/.venv/Scripts/python.exe llms/00_shared/playground/build_playground.py           # the page (~2 s)
  ./ma/.venv/Scripts/python.exe llms/00_shared/playground/build_playground.py --gpt2    # once: GPT-2 weights
                                                                                        # (~2 min measured, 1.5 GB of RAM)
  ./ma/.venv/Scripts/python.exe llms/00_shared/playground/build_playground.py --fonts   # once: fonts (~2 s)
"""
import argparse
import base64
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

SEED = 509
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOGS = ROOT / "logs"
TEMPLATE = HERE / "playground_template.html"
PAGE = HERE / "transformer_playground.html"
GPT2_JSON = HERE / "gpt2_heads.json"
FONTS = HERE / "fonts"
ATTENTION_JSON = ROOT / "llms" / "10_attention" / "results" / "attention_figs.json"
MASKING_JSON = ROOT / "llms" / "10_attention" / "results" / "masking_figs.json"
MAX_MB = 3.0

# ----------------------------------------------------------------------------- figure 5 and 6: GPT-2
SENTENCES = [
    {"id": "creature", "text": "a fluffy blue creature roamed the verdant forest"},      # LLM-4, LLM-5
    {"id": "pronoun", "text": "The cat did not eat because it was tired"},
    {"id": "repeat", "text": "Messi plays football. Messi plays"},                        # LLM-5's induction example
    {"id": "donkey", "text": "Donkey don't die, spring is coming"},                      # LLM-4's shapes slide
]
CACHE_PROMPT = "The cat sat on the"
CACHE_EXTRA = "Today is 7 November 2026."                  # the sentence of the November run (video 03)
CACHE_NEW_TOKENS = 8
# Numbers printed in LLM-5. Layers count from 1 and heads from 0, as on the slides.
LLM5 = {"layer5_head11_previous": 1.00, "layer6_head2_creature_fluffy": 0.62, "heads_over_90": 39,
        "first_share_layer1": 0.22, "first_share_layer10": 0.88}

# ----------------------------------------------------------------------------- figure 3: sqrt(d_k)
DK_STOPS = [2 ** i for i in range(11)]          # 1, 2, 4 ... 1024
N_KEYS = 5
N_DRAWS = 4000                                  # random draws behind the two average-slope lines

# ----------------------------------------------------------------------------- fonts
TEXLIVE = Path("C:/texlive/2025/texmf-dist/fonts/opentype/public")
FONT_FILES = {                                  # name in the template -> (source, characters kept)
    "heading": ("lm/lmsansdemicond10-regular.otf", None),
    "roman": ("lm/lmroman10-regular.otf", None),
    "italic": ("lm/lmroman10-italic.otf", None),
    "bold": ("lm/lmroman10-bold.otf", None),
    "symbols": ("lm-math/latinmodern-math.otf", "\u2212\u221e\u00d7\u00b7\u2211\u22a4\u03b8\u2248\u2208"),
}


def setup_logging():
    LOGS.mkdir(exist_ok=True)
    log = logging.getLogger("build_playground")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sys.stdout.reconfigure(encoding="utf-8")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(LOGS / "build_playground.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def softmax(S):
    e = np.exp(S - S.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# ----------------------------------------------------------------------------- --gpt2
def head_numbers(A):
    """The numbers LLM-5 quotes, from the creature sentence's weights A[layer][head][query][key]."""
    n = A.shape[-1]
    first = A[:, :, 1:, 0].mean(-1)                                   # share on token 0, rows 1..n-1
    prev = np.mean([A[:, :, i, i - 1] for i in range(1, n)], axis=0)
    return {"layer5_head11_previous": float(prev[4, 11]),
            "layer6_head2_creature_fluffy": float(A[5, 2, 3, 1]),
            "heads_over_90": int((first > 0.9).sum()),
            "first_share_layer1": float(first[0].mean()), "first_share_layer10": float(first[9].mean())}


def check_llm5(got, log, where):
    off = {k: (got[k], want) for k, want in LLM5.items() if round(got[k], 2) != want}
    if off:
        raise AssertionError(f"{where}: not the numbers printed in LLM-5 (got, slide): {off}")
    log.info(f"{where}: agrees with LLM-5: { {k: round(v, 3) for k, v in got.items()} }")


def export_gpt2(log):
    """One forward pass per sentence, all 144 heads; weights rounded to 8 bits (a step of 1/255)."""
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")                      # the cached model, never a download
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").eval()
    log.info(f"GPT-2 loaded, {time.time() - t0:.0f} s")
    pieces = lambda ids: [tok.decode([i]) for i in ids]
    out = {"model": "gpt2 (124M)", "transformers": transformers.__version__,
           "date": time.strftime("%Y-%m-%d"),
           "encoding": "uint8 = round(255 * weight), base64, row-major [layer][head][query][key]",
           "sentences": []}
    with torch.no_grad():
        for s in SENTENCES:
            ids = tok(s["text"], return_tensors="pt").input_ids
            att = model(ids, output_attentions=True).attentions
            A = torch.stack([a[0] for a in att]).double().numpy()     # [12][12][n][n]
            if A.shape[:2] != (12, 12) or not np.allclose(A.sum(-1), 1, atol=1e-5):
                raise AssertionError(f"{s['id']}: attention has shape {A.shape} or rows that do not sum to 1")
            q8 = np.rint(255 * A).astype(np.uint8)
            if s["id"] == "creature":
                check_llm5(head_numbers(A), log, "GPT-2, full precision")
                check_llm5(head_numbers(q8 / 255), log, "GPT-2, 8 bits")
            out["sentences"].append({**s, "tokens": pieces(ids[0].tolist()),
                                     "weights": base64.b64encode(q8.tobytes()).decode()})
            log.info(f"{s['id']}: {len(ids[0])} tokens, {q8.nbytes / 1024:.0f} KB")
        ids = tok(CACHE_PROMPT, return_tensors="pt").input_ids
        n = ids.shape[1]
        for _ in range(CACHE_NEW_TOKENS):                             # greedy: always the likeliest token
            ids = torch.cat([ids, model(ids).logits[0, -1].argmax().view(1, 1)], dim=1)
    out["cache"] = {"prompt": pieces(ids[0, :n].tolist()), "new": pieces(ids[0, n:].tolist()),
                    "extra": pieces(tok(CACHE_EXTRA).input_ids)}
    log.info(f"continuation: {out['cache']}")
    GPT2_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"wrote {GPT2_JSON.name}, {GPT2_JSON.stat().st_size / 1024:.0f} KB, {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- --fonts
def export_fonts(log):
    """Latin Modern, cut down to the characters an English page needs."""
    from fontTools import subset
    FONTS.mkdir(exist_ok=True)
    for name, (src, chars) in FONT_FILES.items():
        opt = subset.Options(flavor="woff", layout_features=["kern", "liga", "lnum", "tnum"], desubroutinize=True)
        font = subset.load_font(str(TEXLIVE / src), opt)
        sub = subset.Subsetter(opt)
        sub.populate(text=chars or "".join(map(chr, range(32, 127))) + "\u2212\u00d7\u00b7\u221e")
        sub.subset(font)
        path = FONTS / f"{name}.woff"
        subset.save_font(font, str(path), opt)
        log.info(f"fonts/{path.name}: {path.stat().st_size / 1024:.0f} KB from {src}")


# ----------------------------------------------------------------------------- figure 3's vectors
def sqrt_dk_data(log):
    """One query and five keys of 1,024 random numbers. A vector of length d_k is their first d_k numbers.
    The first 64 repeat attention_figs.py's draw (same generator, same order), so d_k = 64 is the slide."""
    rng = np.random.default_rng(SEED)
    rng.standard_normal((10_000, 2, 64))                              # what the slide's script draws first
    q, K = rng.standard_normal(64), rng.standard_normal((N_KEYS, 64))
    slide = json.loads(ATTENTION_JSON.read_text(encoding="utf-8"))["sqrt_dk"]
    if not np.allclose(np.round(K @ q, 2), slide["raw_scores"]):
        raise AssertionError(f"figure 3 at d_k = 64: {np.round(K @ q, 2)}, the slide has {slide['raw_scores']}")
    longest = DK_STOPS[-1]
    q = np.concatenate([q, rng.standard_normal(longest - 64)])
    K = np.concatenate([K, rng.standard_normal((N_KEYS, longest - 64))], axis=1)

    # Average slope w(1 - w) of softmax over many draws, with and without the division.
    slope = {"raw": [], "scaled": []}
    for dk in DK_STOPS:
        s = np.concatenate([np.einsum("bkd,bd->bk", rng.standard_normal((500, N_KEYS, dk)),
                                      rng.standard_normal((500, dk))) for _ in range(N_DRAWS // 500)])
        for name, S in (("raw", s), ("scaled", s / np.sqrt(dk))):
            w = softmax(S)
            slope[name].append(round(float((w * (1 - w)).mean()), 4))
    log.info(f"average slope, not divided: {slope['raw']}")
    log.info(f"average slope, divided:     {slope['scaled']}")
    numbers = np.concatenate([q[None], K]).astype("<f4")              # rows: q, k1 ... k5
    return {"stops": DK_STOPS, "keys": N_KEYS, "draws": N_DRAWS, "slope": slope,
            "vectors": base64.b64encode(numbers.tobytes()).decode(),
            "slide": {"raw_scores": slide["raw_scores"], "w_scaled": slide["w_scaled"]}}


# ----------------------------------------------------------------------------- the page
def build(log):
    if not GPT2_JSON.exists():
        raise FileNotFoundError(f"{GPT2_JSON} is missing: run this script with --gpt2 once")
    gpt2 = json.loads(GPT2_JSON.read_text(encoding="utf-8"))
    creature = gpt2["sentences"][0]
    n = len(creature["tokens"])
    A = np.frombuffer(base64.b64decode(creature["weights"]), np.uint8).reshape(12, 12, n, n) / 255
    check_llm5(head_numbers(A), log, "gpt2_heads.json")
    data = {"gpt2": gpt2["sentences"], "cache": gpt2["cache"], "sqrtDk": sqrt_dk_data(log),
            "maskScores": json.loads(MASKING_JSON.read_text(encoding="utf-8"))["steps"]["scores"]}

    page = TEMPLATE.read_text(encoding="utf-8")
    fills = {"{{DATA}}": json.dumps(data, ensure_ascii=False).replace("</", "<\\/")}
    for name in FONT_FILES:
        fills["{{FONT_" + name + "}}"] = base64.b64encode((FONTS / f"{name}.woff").read_bytes()).decode()
    for mark, value in fills.items():
        if page.count(mark) != 1:
            raise ValueError(f"the template should contain {mark} exactly once, found {page.count(mark)}")
        page = page.replace(mark, value)
    for banned in ("http://", "https://", "src=", "@import"):          # nothing may be loaded from outside
        if banned in page.replace("http://www.w3.org/", ""):
            raise ValueError(f"the page contains {banned!r}: it must not load anything")
    for ch in "\u2013\u2014\u2018\u2019\u201c\u201d":
        if ch in page:
            raise ValueError(f"the page contains {ch!r} (U+{ord(ch):04X}): use plain hyphens and straight quotes")
    PAGE.write_text(page, encoding="utf-8", newline="\n")
    mb = PAGE.stat().st_size / 1e6
    if mb > MAX_MB:
        raise ValueError(f"{PAGE.name} is {mb:.2f} MB, the limit is {MAX_MB} MB")
    log.info(f"wrote {PAGE.name}, {mb:.2f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpt2", action="store_true", help="run GPT-2 once and write gpt2_heads.json")
    ap.add_argument("--fonts", action="store_true", help="cut the fonts out of TeX Live once, into fonts/")
    args = ap.parse_args()
    log = setup_logging()
    t0 = time.time()
    try:
        if args.gpt2:
            export_gpt2(log)
        if args.fonts:
            export_fonts(log)
        if not (args.gpt2 or args.fonts):
            build(log)
    except Exception:
        log.exception("failed")
        raise
    log.info(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
