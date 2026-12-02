"""L42 figures 01, 05, 05b, 06, 07, 08, 09 - all REAL, all measured by this script.

  01  where BM25 and dense disagree, on both 16-question sets (document's words / own words)
  05  what each keyword-extraction method does to retrieval of the same target (appendix)
  05b the same for the main flow: whole message, the two LLMs' terms, the last sentence
  06  query expansion rescues the paraphrase BM25 could not see
  07  BM25 and cosine live on different scales, so adding them is not fusion
  08  the RRF weight 1/(k + rank), for three values of k
  09  BM25 vs dense vs RRF hybrid on both question sets - the honest result
  results/l42_fusion_both_sets.json  RRF across k and the take-turns merge, both sets

Numbers here are the ones on the slides. Anything that disagreed with the intended story
changed the story: see the provenance block of 09_rag_hybrid_rerank.tex.

Run:  USE_TF=0 ./ma/.venv/Scripts/python.exe llms/04_rag/py_src/l42_retrieval_figs.py   (~40 s)
"""

import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer

from l41_data import CHUNKS, CHUNK_LABELS, tokenize
from l42_data import (EVAL_QUERIES, OWN_WORDS_QUERIES, QUESTION_ONLY, RAMBLING, RAMBLING_TARGET, RRF_K,
                      bm25_scores, corpus_tokens, llm_replies, ranks_from_scores, rrf_fuse)
from l42_keywords import STOPWORDS, keybert, rake, yake

ARM_RED, ARM_BLUE, ARM_ORANGE = "#D90012", "#0033A0", "#F2A800"
GREY = "#666666"
MODEL_NAME = "intfloat/multilingual-e5-small"

FIG = Path(__file__).resolve().parent.parent / "fig"
RESULTS = Path(__file__).resolve().parent.parent / "results"
LOGS = Path("logs")
LOGS.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(LOGS / "l42_retrieval_figs.log", encoding="utf-8")],
)
log = logging.getLogger(__name__)

plt.rcParams.update({
    "font.size": 7,  # layout pass 2026-10-05: figures drawn at slot size
    "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 140,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"{name}.pdf"
    for attempt in range(1, 6):        # transient Windows lock (errno 22), see _learnings
        try:
            fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
            break
        except OSError as e:
            if e.errno != 22 or attempt == 5:
                log.error("could not write %s: %s", out, e)
                raise
            log.warning("errno 22 on %s, retry %d/4", out.name, attempt)
            time.sleep(1)
    plt.close(fig)
    log.info("wrote %s", out)


def dense(model, chunk_vecs, query):
    return chunk_vecs @ model.encode([f"query: {query}"], normalize_embeddings=True)[0]


def question_sets():
    """The two 16-question sets as (name, [(text, target), ...]), same needs, same order."""
    return [("in the document's words", [(t, g) for t, g, _ in EVAL_QUERIES]),
            ("in the user's own words", list(OWN_WORDS_QUERIES))]


def ranks_for(model, chunk_vecs, docs_tok, queries):
    """Per question: (BM25 rank list, dense rank list, target, BM25 score of the target)."""
    out = []
    for text, target in queries:
        bs = bm25_scores(text, docs_tok)
        out.append((ranks_from_scores(bs), ranks_from_scores(dense(model, chunk_vecs, text)), target,
                    float(bs[target])))
    return out


# --- the data frame: word overlap ------------------------------------------------------
def overlap_check(docs_tok):
    """The "Our data" frame says 14 of 16 EVAL_QUERIES share a content word with their answer, 0 of 16 own-words."""
    def shares(text, target):
        return bool({w for w in tokenize(text) if w not in STOPWORDS} & set(docs_tok[target]))
    got = (sum(shares(t, g) for t, g, _ in EVAL_QUERIES), sum(shares(t, g) for t, g in OWN_WORDS_QUERIES))
    log.info("data: questions sharing a content word with their answer: document's words %d/16, own words %d/16", *got)
    if got != (14, 0):
        raise ValueError(f"overlap counts changed: {got}; the data frame quotes 14 of 16 and none")


# --- figure 01 -------------------------------------------------------------------------
def fig_win_scatter(model, chunk_vecs, docs_tok):
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.05), sharex=True, sharey=True)   # slot: 0.84 width
    lim = 19.5
    for ax, (name, queries) in zip(axes, question_sets()):
        rows = ranks_for(model, chunk_vecs, docs_tok, queries)
        pts = [(int(b[t]), int(d[t])) for b, d, t, _ in rows]
        counts = Counter(pts)
        disagree = sum(abs(bx - dy) > 2 for bx, dy in pts)
        both_first = counts[(1, 1)]
        log.info("01 %s: %s | disagree %d, both first %d, dense first %d", name, dict(counts), disagree,
                 both_first, sum(dy == 1 for _, dy in pts))
        if name.endswith("document's words"):
            dense_first = sum(dy == 1 for _, dy in pts)   # the cost frame quotes "14 of 16"
            if both_first != 12 or counts[(17, 4)] != 1 or dense_first != 14 or disagree != 1:
                raise ValueError(f"win scatter changed: {dict(counts)}; the frame quotes 12 at (1, 1), one at (17, 4)")
        elif (disagree, both_first, sum(dy == 1 for _, dy in pts)) != (12, 1, 7):
            raise ValueError(f"own-words scatter changed: disagree {disagree}, both first {both_first}; "
                             "the frames quote 12, 1 and 7 first for the embeddings")

        ax.plot([0.6, lim], [0.6, lim], color=GREY, lw=0.8, ls=":", zorder=1)
        for (bx, dy), n in counts.items():
            colour = ARM_RED if abs(bx - dy) > 2 else ARM_BLUE
            ax.scatter([bx], [dy], s=14 + 8 * n, color=colour, alpha=0.85, zorder=3, edgecolor="white", lw=0.6)
        ax.set_title(f"{name}:\ndisagree on {disagree} of 16", fontsize=7,
                     color=ARM_RED if disagree > 2 else ARM_BLUE)
        ax.set_xlim(-1.2, lim)
        ax.set_ylim(-1.2, lim)
        ax.set_xlabel("BM25 rank of the answer")
        if name.endswith("document's words"):
            ax.annotate(f"{both_first} questions here\n(both found it first)", xy=(1, 1), xytext=(4.5, 6.5),
                        fontsize=6.2, color=ARM_BLUE, fontweight="bold", ha="left", va="center",
                        arrowprops=dict(arrowstyle="->", color=ARM_BLUE, lw=0.8))
            ax.annotate("BM25 score 0.000", xy=(17, 4), xytext=(14.5, 10.5), fontsize=6.2, color=ARM_RED,
                        fontweight="bold", ha="center", va="bottom",
                        arrowprops=dict(arrowstyle="->", color=ARM_RED, lw=0.8))
    axes[0].set_ylabel("embedding rank of the answer")
    fig.tight_layout(w_pad=1.2)
    save(fig, "l42_01_win_scatter")


# --- figures 05 and 06 -----------------------------------------------------------------
def fig_keyword_payoff(model, chunk_vecs, docs_tok):
    rk, _, _ = rake(RAMBLING)
    yk, _, _ = yake(RAMBLING)
    kb, _ = keybert(RAMBLING, model)
    llm = llm_replies()
    variants = [
        ("the whole\nmessage", RAMBLING),
        ("RAKE\ntop-3", " ".join(p for p, _ in rk[:3])),
        ("YAKE\ntop-3", " ".join(p for p, _ in yk[:3])),
        ("KeyBERT\ntop-3", " ".join(p for p, _ in kb[:3])),
        ("GPT-4o\nmini", llm["openai/gpt-4o-mini"]),
        ("GPT-6.1\nTerra", llm["openai/gpt-6.1-terra"]),
        ("the last\nsentence", QUESTION_ONLY),
    ]

    br, dr, tops = [], [], []
    for name, q in variants:
        bs, ds = bm25_scores(q, docs_tok), dense(model, chunk_vecs, q)
        br.append(int(ranks_from_scores(bs)[RAMBLING_TARGET]))
        dr.append(int(ranks_from_scores(ds)[RAMBLING_TARGET]))
        tops.append(CHUNK_LABELS[int(np.argmax(bs))])
        log.info("05 %-16s BM25 rank %d (top hit %r) | dense rank %d | %r",
                 name.replace("\n", " "), br[-1], tops[-1], dr[-1], q)
    if (br, dr) != ([2, 2, 2, 1, 2, 1, 1], [2, 3, 2, 2, 2, 1, 1]):
        raise ValueError(f"keyword payoff changed: BM25 {br}, dense {dr}; the frames quote "
                         "BM25 2 2 2 1 2 1 1 and dense 2 3 2 2 2 1 1")
    # The frame "What decides it" quotes these four BM25 scores.
    quoted = []
    for m in ("openai/gpt-4o-mini", "openai/gpt-6.1-terra"):
        bs = bm25_scores(llm[m], docs_tok)
        quoted += [round(float(bs[1]), 2), round(float(bs[RAMBLING_TARGET]), 2)]
    log.info("05 maintenance / answer chunk: GPT-4o mini %s, Terra %s", quoted[:2], quoted[2:])
    if quoted != [3.72, 2.98, 1.85, 2.98]:
        raise ValueError(f"story-word scores changed: {quoted}; the frame quotes 3.72, 2.98, 1.85, 2.98")
    if any("operating" in d for d in docs_tok) or "operating" in RAMBLING:
        raise ValueError("the frame says 'operating' is in no chunk and not in the message")

    # Appendix: all seven variants. Main flow (since 2026-12-02, extractors moved to the appendix): no extractor,
    # the two LLMs, and the last sentence.
    payoff_bars([variants[i][0] for i in range(7)], br, dr, tops, (4.75, 1.62),
                "Extracting keywords is not free improvement", "l42_05_keyword_payoff")
    keep = [0, 4, 5, 6]
    payoff_bars([variants[i][0] for i in keep], [br[i] for i in keep], [dr[i] for i in keep],
                [tops[i] for i in keep], (3.6, 1.55), "What the search sees decides it",
                "l42_05b_rewrite_payoff")


def payoff_bars(names, br, dr, tops, size, title, out):
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=size)   # drawn at slot size
    b1 = ax.bar(x - w / 2, br, w, color=ARM_ORANGE, label="BM25 (keywords)")
    b2 = ax.bar(x + w / 2, dr, w, color=ARM_BLUE, label="dense (embeddings)")
    ax.bar_label(b1, fmt="%d", fontsize=6.5, fontweight="bold", padding=1.5)
    ax.bar_label(b2, fmt="%d", fontsize=6.5, fontweight="bold", padding=1.5)

    for xi, t in enumerate(tops):
        colour = ARM_RED if t != "press 2.5 bar" else "#2E8B57"
        ax.text(xi, -0.95, t.replace(" ", "\n", 1), fontsize=5.8, color=colour, ha="center",
                va="top")
    ax.text(-0.62, -0.95, "BM25's\ntop hit:", fontsize=5.8, color=GREY, ha="right", va="top")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("rank of the answer\n(1 = found it)")
    ax.set_ylim(0, max(br + dr) + 1.5)
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.tick_params(axis="x", length=0)
    save(fig, out)


def fig_expansion(docs_tok):
    base = "How warm is the room where the cheese matures?"
    steps = [
        ("the question\nas typed", base),
        ("+ generic:\ntemperature,\ndegrees, heat", base + " temperature degrees heat"),
        ("+ domain:\nchamber, cellar,\nripening, ageing",
         base + " temperature degrees heat chamber cellar ripening ageing"),
    ]
    ranks, scores = [], []
    for name, q in steps:
        bs = bm25_scores(q, docs_tok)
        ranks.append(int(ranks_from_scores(bs)[9]))
        scores.append(float(bs[9]))
        log.info("06 %-22s BM25 rank %2d score %.3f", name.replace("\n", " "), ranks[-1], scores[-1])
    if ranks != [17, 6, 2]:
        raise ValueError(f"expansion ranks changed: {ranks}; the frame quotes 17 -> 6 -> 2")

    fig, ax = plt.subplots(figsize=(2.75, 1.38))   # drawn at slot size: 0.50 width
    bars = ax.bar([s[0] for s in steps], ranks,
                  color=[ARM_RED, ARM_ORANGE, "#2E8B57"], width=0.55)
    ax.bar_label(bars, labels=[f"rank {r}\nscore {s:.2f}" for r, s in zip(ranks, scores)],
                 fontsize=6, fontweight="bold", padding=1.5)
    ax.set_ylim(0, max(ranks) * 1.4)
    ax.set_ylabel("BM25 rank of the answer\n(1 = found it)")
    ax.set_title("The query BM25 scored 0.000 on,\nafter adding words to it", fontsize=7)
    ax.tick_params(axis="x", length=0, labelsize=6)
    save(fig, "l42_06_expansion")


# --- figure 07 -------------------------------------------------------------------------
def fig_score_scales(model, chunk_vecs, docs_tok):
    q = EVAL_QUERIES[0][0]
    bs, ds = bm25_scores(q, docs_tok), dense(model, chunk_vecs, q)
    naive = bs + ds
    top_bm = [CHUNK_LABELS[i] for i in np.argsort(-bs)[:3]]
    top_sum = [CHUNK_LABELS[i] for i in np.argsort(-naive)[:3]]
    log.info("07 BM25 range [%.3f, %.3f]  cosine range [%.3f, %.3f]",
             bs.min(), bs.max(), ds.min(), ds.max())
    log.info("07 top-3 by BM25 %s | by naive sum %s | identical: %s",
             top_bm, top_sum, top_bm == top_sum)
    got = tuple(round(float(v), 3) for v in (bs.min(), bs.max(), ds.min(), ds.max()))
    if got != (0.0, 3.021, 0.710, 0.858) or top_bm != top_sum:
        raise ValueError(f"score ranges changed: {got}; the slides quote 0.000-3.021 and 0.710-0.858, identical top 3")

    fig, ax = plt.subplots(figsize=(3.42, 1.25))   # drawn at slot size: 0.62 width
    ax.scatter(bs, np.full_like(bs, 1.0), s=22, color=ARM_ORANGE, alpha=0.8,
               edgecolor="white", lw=0.5, zorder=3)
    ax.scatter(ds, np.full_like(ds, 0.35), s=22, color=ARM_BLUE, alpha=0.8,
               edgecolor="white", lw=0.5, zorder=3)
    ax.hlines([1.0, 0.35], -0.05, 3.25, color=GREY, lw=0.6, zorder=1)

    ax.annotate(f"BM25: {bs.min():.2f} to {bs.max():.2f}", (3.3, 1.0), fontsize=6.5,
                color=ARM_ORANGE, fontweight="bold", va="center")
    ax.annotate(f"cosine: {ds.min():.2f} to {ds.max():.2f}", (3.3, 0.35), fontsize=6.5,
                color=ARM_BLUE, fontweight="bold", va="center")

    ax.set_yticks([])
    ax.set_ylim(0.15, 1.2)
    ax.set_xlim(-0.15, 4.9)
    ax.set_xlabel("score for each of the 18 chunks, same query")
    ax.set_title("One score runs 0 to 3, the other lives inside a 0.15-wide band")
    for s in ["left", "right", "top"]:
        ax.spines[s].set_visible(False)
    fig.text(0.5, -0.27,
             "Adding them: the top 3 is exactly BM25's top 3. The embedder gets no vote.",
             ha="center", va="top", fontsize=6.5, color=ARM_RED, style="italic")
    save(fig, "l42_07_score_scales")


# --- figure 08 -------------------------------------------------------------------------
def fig_rrf_curve():
    ranks = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(2.75, 1.5))   # drawn at slot size: 0.50 width
    for k, colour in [(0, ARM_RED), (10, ARM_ORANGE), (60, ARM_BLUE)]:
        w = 1.0 / (k + ranks)
        ax.plot(ranks, w / w[0], "o-", ms=2.5, color=colour, lw=1.1)
        ax.text(20.7, (w / w[0])[-1], f"k = {k}", color=colour, fontsize=6.5,
                fontweight="bold", va="center")
        log.info("08 k=%2d: weight(1)=%.4f weight(2)=%.4f ratio %.2f",
                 k, 1 / (k + 1), 1 / (k + 2), (1 / (k + 1)) / (1 / (k + 2)))
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("rank in one list")
    ax.set_ylabel("weight, relative to rank 1")
    ax.set_title(r"$1/(k + \mathrm{rank})$: bigger $k$ means rank 1 is not king")
    save(fig, "l42_08_rrf_curve")


# --- figure 09 -------------------------------------------------------------------------
def mrr_of(ranks):
    return float(np.mean([1.0 / r for r in ranks]))


def fig_hybrid_gain(model, chunk_vecs, docs_tok):
    names = ["BM25\nalone", "embeddings\nalone", "RRF\nhybrid"]
    colours = [ARM_ORANGE, ARM_BLUE, "#2E8B57"]
    quoted = {"in the document's words": (0.837, 0.922, 0.913), "in the user's own words": (0.206, 0.613, 0.358)}
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.6), sharey=True)   # drawn at slot size: 0.80 width
    all_mrr = {}
    for ax, (name, queries) in zip(axes, question_sets()):
        rows = ranks_for(model, chunk_vecs, docs_tok, queries)
        b = [int(br[t]) for br, _, t, _ in rows]
        d = [int(dr[t]) for _, dr, t, _ in rows]
        h = [int(ranks_from_scores(rrf_fuse([br, dr]))[t]) for br, dr, t, _ in rows]
        mrr = [mrr_of(a) for a in (b, d, h)]
        firsts = [a.count(1) for a in (b, d, h)]
        all_mrr[name] = mrr
        for n, m, f, a in zip(names, mrr, firsts, (b, d, h)):
            log.info("09 %s | %-16s MRR %.3f  first %d/16  worst rank %d", name, n.replace("\n", " "), m, f, max(a))
        if tuple(round(m, 3) for m in mrr) != quoted[name]:
            raise ValueError(f"hybrid numbers changed for {name}: {mrr}; the frame quotes {quoted[name]}")
        if name.endswith("document's words") and (max(d), max(h)) != (4, 9):
            raise ValueError("the frames quote the cheese-room question moving from rank 4 to rank 9")
        if mrr[2] > max(mrr[0], mrr[1]):
            raise ValueError("hybrid now beats both halves - the deck's honest-negative frames "
                             "and the provenance block must be rewritten, not silently left")
        bars = ax.bar(names, mrr, color=colours, width=0.55)
        ax.bar_label(bars, labels=[f"{m:.3f}\n{f}/16 first" for m, f in zip(mrr, firsts)], fontsize=5.8,
                     fontweight="bold", padding=1.5)
        ax.set_ylim(0, 1.25)
        ax.set_title(name, fontsize=7)
        ax.tick_params(axis="x", length=0, labelsize=6)
    axes[0].set_ylabel("average of 1/rank (MRR)")
    fig.tight_layout(w_pad=1.0)
    save(fig, "l42_09_hybrid_gain")
    return all_mrr


def fusion_numbers(model, chunk_vecs, docs_tok):
    """The numbers on the 'take turns', 'where 60 comes from' frames: RRF across k, and the naive merge.

    Written to results/l42_fusion_both_sets.json (the record); the frames quote it.
    """
    def take_turns(br, dr, first):
        a, b = (np.argsort(br), np.argsort(dr)) if first == "bm25" else (np.argsort(dr), np.argsort(br))
        merged = []
        for x, y in zip(a, b):
            for z in (int(x), int(y)):
                if z not in merged:
                    merged.append(z)
        return merged

    record = {}
    for name, queries in question_sets():
        rows = ranks_for(model, chunk_vecs, docs_tok, queries)
        rec = {"rrf_by_k": {}, "take_turns": {}}
        for k in (0, 1, 5, 10, 20, 60, 100, 1000):
            r = [int(ranks_from_scores(rrf_fuse([br, dr], k=k))[t]) for br, dr, t, _ in rows]
            rec["rrf_by_k"][k] = {"mrr": round(mrr_of(r), 3), "worst": max(r), "ranks": r}
        for first in ("embeddings", "bm25"):
            r = [take_turns(br, dr, first).index(t) + 1 for br, dr, t, _ in rows]
            rec["take_turns"][first] = {"mrr": round(mrr_of(r), 3), "worst": max(r), "ranks": r}
        record[name] = rec
        log.info("fusion %s: RRF by k %s | take turns %s", name,
                 {k: v["mrr"] for k, v in rec["rrf_by_k"].items()}, {k: v["mrr"] for k, v in rec["take_turns"].items()})
    doc, own = record["in the document's words"], record["in the user's own words"]
    got = (doc["take_turns"]["embeddings"]["mrr"], doc["take_turns"]["bm25"]["mrr"],
           own["take_turns"]["embeddings"]["mrr"], own["take_turns"]["bm25"]["mrr"],
           doc["rrf_by_k"][0]["mrr"], doc["rrf_by_k"][1000]["mrr"], own["rrf_by_k"][0]["mrr"], own["rrf_by_k"][60]["mrr"])
    if got != (0.919, 0.856, 0.586, 0.388, 0.917, 0.912, 0.463, 0.358):
        raise ValueError(f"fusion numbers changed: {got}; the frames quote take turns 0.919 / 0.856 and 0.586 / 0.388, "
                         "RRF 0.917 (k=0) to 0.912 (k=1000), and 0.463 (k=0) vs 0.358 (k=60)")
    out = RESULTS / "l42_fusion_both_sets.json"
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    log.info("wrote %s", out)


def main():
    log.info("loading %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    chunk_vecs = model.encode([f"passage: {c}" for c in CHUNKS], normalize_embeddings=True)
    docs_tok = corpus_tokens()

    overlap_check(docs_tok)
    fig_win_scatter(model, chunk_vecs, docs_tok)
    fig_keyword_payoff(model, chunk_vecs, docs_tok)
    fig_expansion(docs_tok)
    fig_score_scales(model, chunk_vecs, docs_tok)
    fig_rrf_curve()
    fig_hybrid_gain(model, chunk_vecs, docs_tok)
    fusion_numbers(model, chunk_vecs, docs_tok)
    log.info("RRF k = %d; done: 7 figures and results/l42_fusion_both_sets.json", RRF_K)


if __name__ == "__main__":
    main()
