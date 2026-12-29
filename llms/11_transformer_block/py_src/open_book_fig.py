"""LLM-5 "The Transformer block": the same fact question, closed book and open book (added 2026-12-29).

The cold open shows that GPT-2 small knows Messi's sport and not Mkhitaryan's. Students built RAG in
videos 08 to 11, so the natural next question is: does a document in the prompt repair the missing fact?
Measured on GPT-2 small, one forward pass per prompt, probabilities of the next token:

  closed book   the cold open's prompt, nothing else
  answer word   a sentence that contains the word "football"
  paraphrase    a sentence that implies football and never says it
  wrong         a sentence that says something false (chess)

Generates llms/11_transformer_block/fig/blk_open_book.pdf from results/open_book_gpt2.json.

Run:
  ./ma/.venv/Scripts/python.exe llms/11_transformer_block/py_src/open_book_fig.py --gpt2   # once (~20 s)
  ./ma/.venv/Scripts/python.exe llms/11_transformer_block/py_src/open_book_fig.py          # figure (~3 s)
"""
import json
import logging
import sys
import time

import block_figs as bf
from block_figs import ARMBLUE, ARMRED, GREEN, INK, LIGHT, RESULTS, ROOT, plt, save

OUT_JSON = RESULTS / "open_book_gpt2.json"
QUESTION = "{name} plays the sport of"
PEOPLE = ["Lionel Messi", "Henrikh Mkhitaryan"]
DOCUMENTS = [
    ("closed book", ""),
    ("answer word", "{name} is a professional football player. "),
    ("paraphrase", "{name} is a midfielder who scored two goals in the Champions League. "),
    ("wrong", "{name} is a professional chess player. "),
]
WATCH = [" football", " soccer", " hockey", " chess"]


def compute_gpt2(log):
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the local copy only, never a download
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    watch = {w: tok.encode(w) for w in WATCH}
    if any(len(ids) != 1 for ids in watch.values()):
        raise ValueError(f"every watched word must be one token: {watch}")
    R = {"model": "gpt2 (124M)", "date": time.strftime("%Y-%m-%d"), "runs": []}
    with torch.no_grad():
        for name in PEOPLE:
            for kind, document in DOCUMENTS:
                prompt = (document + QUESTION).format(name=name)
                p = model(tok(prompt, return_tensors="pt").input_ids).logits[0, -1].softmax(-1)
                top = p.topk(5)
                R["runs"].append({
                    "name": name, "kind": kind, "prompt": prompt,
                    "top5": [[tok.decode([int(i)]), round(100 * float(v), 1)] for v, i in zip(top.values, top.indices)],
                    "watch": {w: round(100 * float(p[ids[0]]), 1) for w, ids in watch.items()}})
                log.info(f"{name} / {kind}: {R['runs'][-1]['top5']}  {R['runs'][-1]['watch']}")
    RESULTS.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info(f"wrote {OUT_JSON.name}")


def fig_open_book(R, log):
    """Mkhitaryan only: for each document, football / soccer / hockey / chess."""
    runs = {r["kind"]: r for r in R["runs"] if r["name"] == "Henrikh Mkhitaryan"}
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.35), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.84, bottom=0.05, wspace=0.12)
    colours = {" football": GREEN, " soccer": GREEN, " hockey": LIGHT, " chess": ARMRED}
    biggest = max(max(r["watch"].values()) for r in runs.values())
    for ax, (kind, _) in zip(axes, DOCUMENTS):
        words = WATCH[::-1]
        values = [runs[kind]["watch"][w] for w in words]
        bars = ax.barh([w.strip() for w in words], values, color=[colours[w] for w in words], height=0.7)
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], fontsize=6.5, padding=2, color=INK)
        ax.set_xlim(0, biggest * 1.45)
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=6.5, length=0)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.set_title({"closed book": "no document", "answer word": "says football", "paraphrase": "only implies it",
                      "wrong": "says chess"}[kind], fontsize=7.5, color=ARMBLUE, pad=4)
    save(fig, "blk_open_book.pdf", log)


def main():
    log = bf.setup_logging()
    log.addHandler(logging.FileHandler(ROOT / "logs" / "open_book_fig.log", encoding="utf-8"))
    t0 = time.time()
    if "--gpt2" in sys.argv[1:]:
        compute_gpt2(log)
    if not OUT_JSON.exists():
        raise FileNotFoundError(f"{OUT_JSON} is missing: run with --gpt2 once")
    fig_open_book(json.loads(OUT_JSON.read_text(encoding="utf-8")), log)
    log.info(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
