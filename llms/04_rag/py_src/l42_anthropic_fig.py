"""Deck 09 (RAG 2), review round 3 (C4): what Anthropic's 2024 study measured about adding BM25 to embeddings.

Source: Anthropic, "Introducing Contextual Retrieval", 19 Sep 2024, Appendix II ("Full breakdown of experiment
results", PDF linked from the post), chart "1 minus recall @ 20 results". The bar labels were transcribed by hand on
2026-12-02 from that chart: 5 datasets x 6 embedding models x 6 configurations, % of questions whose needed chunk is
NOT in the top 20. Check: the Gemini text-004 averages over the 5 datasets reproduce the post's headline numbers
(5.7, 3.7, 2.9, 1.9), so the transcription is guarded by the script.

Writes results/l42_anthropic_appendix.json (the transcription, the record) and
  fig/l42_23_anthropic_hybrid.pdf   TRANSCRIBED - embeddings alone vs + BM25 (no context step), per dataset, for their
                                    best embedder and for a weaker one

Run:  ./ma/.venv/Scripts/python.exe llms/04_rag/py_src/l42_anthropic_fig.py   (~3 s)
"""

import json
import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM_RED, ARM_BLUE, ARM_ORANGE = "#D90012", "#0033A0", "#F2A800"
GREY = "#666666"
HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "fig"
OUT = HERE.parent / "results" / "l42_anthropic_appendix.json"
LOGS = Path("logs")
LOGS.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(LOGS / "l42_anthropic_fig.log", encoding="utf-8")])
log = logging.getLogger(__name__)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140})

CONFIGS = ["embeddings", "embeddings + BM25", "reranked embeddings + BM25", "contextual embeddings",
           "contextual embeddings + contextual BM25", "reranked contextual embeddings + contextual BM25"]
DATASETS = ["codebases", "codebases, vague questions", "fiction", "arXiv papers", "science papers"]
# FAILED[dataset][embedder] = the six configurations above, in % (Appendix II, 1 minus recall@20).
FAILED = {
    "codebases": {
        "Voyage-2": [9.9, 9.2, 4.9, 7.2, 4.9, 2.9], "Voyage Large-2": [7.7, 8.1, 5.6, 6.2, 5.3, 2.1],
        "Cohere Multilingual v3.0": [9.1, 9.4, 5.5, 5.4, 5.5, 3.3], "Cohere English v3.0": [10.1, 10.5, 5.4, 8.2, 5.6, 2.9],
        "Gemini 001": [8.8, 7.0, 5.6, 6.7, 4.9, 2.9], "Gemini Text 004": [9.6, 8.2, 5.2, 6.5, 5.0, 2.9]},
    "codebases, vague questions": {
        "Voyage-2": [8.5, 7.1, 5.2, 3.9, 4.1, 3.7], "Voyage Large-2": [7.6, 6.6, 5.2, 6.2, 4.6, 4.2],
        "Cohere Multilingual v3.0": [9.1, 8.8, 5.2, 6.8, 5.4, 3.7], "Cohere English v3.0": [7.9, 7.2, 5.2, 7.7, 5.1, 4.2],
        "Gemini 001": [10.8, 8.1, 5.1, 5.9, 5.2, 4.1], "Gemini Text 004": [6.9, 7.0, 5.1, 5.6, 5.0, 4.1]},
    "fiction": {
        "Voyage-2": [13.0, 7.8, 5.5, 7.0, 2.9, 1.4], "Voyage Large-2": [13.1, 6.8, 4.8, 7.8, 2.8, 1.1],
        "Cohere Multilingual v3.0": [19.0, 8.5, 5.3, 8.0, 2.9, 1.1], "Cohere English v3.0": [17.9, 9.7, 5.9, 7.9, 3.3, 1.7],
        "Gemini 001": [9.5, 7.9, 5.5, 4.2, 2.8, 1.3], "Gemini Text 004": [7.4, 6.4, 5.2, 3.1, 2.4, 1.2]},
    "arXiv papers": {
        "Voyage-2": [3.5, 2.7, 1.0, 2.9, 2.0, 1.0], "Voyage Large-2": [2.2, 2.3, 1.0, 2.0, 1.6, 1.0],
        "Cohere Multilingual v3.0": [15.4, 5.2, 1.6, 4.6, 2.6, 1.0], "Cohere English v3.0": [14.2, 4.6, 1.5, 4.4, 1.9, 1.0],
        "Gemini 001": [7.0, 4.0, 1.1, 2.5, 1.9, 1.1], "Gemini Text 004": [2.7, 2.3, 1.0, 2.0, 1.5, 1.0]},
    "science papers": {
        "Voyage-2": [3.8, 1.6, 0.7, 2.7, 1.0, 0.4], "Voyage Large-2": [3.2, 1.4, 0.9, 2.3, 0.9, 0.3],
        "Cohere Multilingual v3.0": [5.8, 1.9, 0.9, 3.6, 1.0, 0.6], "Cohere English v3.0": [4.7, 1.6, 0.7, 3.3, 0.8, 0.5],
        "Gemini 001": [3.7, 1.7, 0.9, 2.5, 0.8, 0.5], "Gemini Text 004": [1.9, 0.9, 0.9, 1.4, 0.6, 0.4]},
}
HEADLINE = [5.7, 3.7, 2.9, 1.9]   # the post: baseline, contextual emb., + contextual BM25, + reranking (Gemini Text 004)
SHOWN = [("Gemini Text 004", "their best embedder (Gemini text-004)"),
         ("Cohere Multilingual v3.0", "a weaker one (Cohere multilingual v3)")]


def averages(embedder):
    return [float(np.mean([FAILED[d][embedder][c] for d in DATASETS])) for c in range(len(CONFIGS))]


def check():
    g = averages("Gemini Text 004")
    got = [round(g[i], 1) for i in (0, 3, 4, 5)]
    if got != HEADLINE:
        raise ValueError(f"Gemini Text 004 averages {got} do not reproduce the post's headline {HEADLINE}: "
                         "a transcription error in FAILED")
    worse = [(d, e) for d in DATASETS for e in FAILED[d] if FAILED[d][e][1] > FAILED[d][e][0]]
    log.info("headline reproduced %s; embeddings + BM25 worse than embeddings alone in %d of 30 cells: %s",
             got, len(worse), worse)
    quoted = (round(g[1], 1), round(averages("Cohere Multilingual v3.0")[0], 1),
              round(averages("Cohere Multilingual v3.0")[1], 1), len(worse))
    if quoted != (5.0, 11.7, 6.8, 5):
        raise ValueError(f"quoted numbers changed: {quoted}; the frame quotes 5.7 -> 5.0, 11.7 -> 6.8, 5 of 30 worse")
    return worse


def fig(worse):
    fig, axes = plt.subplots(1, 2, figsize=(4.75, 1.9), sharey=True)   # drawn at slot size: 0.80 width
    labels = ["code", "code,\nvague", "fiction", "arXiv", "science", "avg."]
    x = np.arange(len(labels))
    w = 0.42
    for ax, (emb, title) in zip(axes, SHOWN):
        alone = [FAILED[d][emb][0] for d in DATASETS] + [averages(emb)[0]]
        bm25 = [FAILED[d][emb][1] for d in DATASETS] + [averages(emb)[1]]
        b1 = ax.bar(x - w / 2, alone, w, color=ARM_BLUE, label="embeddings alone")
        b2 = ax.bar(x + w / 2, bm25, w, color=ARM_ORANGE, label="embeddings + BM25 (rank fusion)")
        for bars in (b1, b2):
            ax.bar_label(bars, labels=[f"{b.get_height():.1f}" for b in bars], padding=1.5, fontsize=6.3, rotation=90)
        ax.axvline(4.5, color="#BBBBBB", lw=0.6)
        ax.set_xticks(x, labels, fontsize=6.0)
        ax.set_title(title, fontsize=7)
        ax.set_ylim(0, 24)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("% of questions: needed\nchunk not in the top 20", fontsize=6.5)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.6, rect=(0, 0, 1, 0.88))
    fig.legend(handles, lbls, loc="upper center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "l42_23_anthropic_hybrid.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    log.info("wrote %s", out)


def main():
    worse = check()
    OUT.write_text(json.dumps({
        "source": "Anthropic, 'Introducing Contextual Retrieval', 19 Sep 2024, Appendix II, chart '1 minus recall @ 20 "
                  "results'; bar labels transcribed by hand 2026-12-02",
        "metric": "% of questions whose needed chunk is not in the top 20 (1 - recall@20)",
        "configs": CONFIGS, "datasets": DATASETS, "failed_pct": FAILED,
        "averages": {e: [round(v, 2) for v in averages(e)] for e in FAILED[DATASETS[0]]},
        "bm25_worse_than_embeddings_alone": worse}, indent=1), encoding="utf-8")
    log.info("wrote %s", OUT)
    fig(worse)


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    log.info("done in %.1f s", time.perf_counter() - t0)
