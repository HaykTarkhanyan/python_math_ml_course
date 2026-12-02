"""Deck 09 (RAG 2) with a real cross-encoder: cross-encoder/ms-marco-MiniLM-L6-v2 (instructor's pick, Q38, 2026-12-02).

Replaces the "12-layer stand-in" the cascade used before. Measures, all on this laptop's CPU:

  1. reranking the embeddings' top 10 on both 16-question sets (document's words / own words)
  2. the two contradictory revisions: no dates, dates in the chunk, today's date in the question,
     and a "today" before the newer revision existed (the test that separates date reasoning from string matching)
  3. time to score 100 (question, chunk) pairs, measured once and kept (delete the JSON to re-time)
  4. what the model reads for one pair: the tokens, the segment ids, the raw score

Writes results/l42_cross_encoder.json (the record) and
  fig/l42_19_rerank_gain.pdf      REAL - per question, the answer's rank before and after reranking (own words)
  fig/l42_20_reranker_input.pdf   REAL - the token sequence of one pair and the one number that comes out

Run:  USE_TF=0 ./ma/.venv/Scripts/python.exe llms/04_rag/py_src/l42_cross_encoder.py   (~40 s; first run also
      downloads the ~90 MB model)
"""

import json
import logging
import os
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from l41_data import CHUNK_LABELS, CHUNKS
from l42_data import EVAL_QUERIES, OWN_WORDS_QUERIES, REVISION_QUERY, REVISIONS, ranks_from_scores

ARM_RED, ARM_BLUE, ARM_ORANGE = "#D90012", "#0033A0", "#F2A800"
GREEN, GREY = "#2E8B57", "#666666"
CE_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
BI_NAME = "intfloat/multilingual-e5-small"
TOP = 10

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "fig"
OUT = HERE.parent / "results" / "l42_cross_encoder.json"
LOGS = Path("logs")
LOGS.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(LOGS / "l42_cross_encoder.log", encoding="utf-8")])
log = logging.getLogger(__name__)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140})


def save(fig, name):
    out = FIG / f"{name}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    log.info("wrote %s", out)


def mrr_of(ranks):
    return round(float(np.mean([1.0 / r for r in ranks])), 3)


def rerank_both_sets(ce, bi, chunk_vecs):
    sets = {"in the document's words": [(t, g) for t, g, _ in EVAL_QUERIES], "in the user's own words": OWN_WORDS_QUERIES}
    out = {}
    for name, queries in sets.items():
        rows = []
        for q, target in queries:
            ds = chunk_vecs @ bi.encode([f"query: {q}"], normalize_embeddings=True, show_progress_bar=False)[0]
            top = [int(i) for i in np.argsort(-ds)[:TOP]]
            s = ce.predict([(q, CHUNKS[i]) for i in top], show_progress_bar=False)
            order = [top[i] for i in np.argsort(-s)]
            after = order.index(target) + 1 if target in order else None
            if after is None:
                raise ValueError(f"answer not in the embeddings' top {TOP} for {q!r}; the frame assumes it always is")
            rows.append({"question": q, "target": CHUNK_LABELS[target], "dense_rank": int(ranks_from_scores(ds)[target]),
                         "reranked_rank": after})
        before, after = [r["dense_rank"] for r in rows], [r["reranked_rank"] for r in rows]
        summary = {"mrr_before": mrr_of(before), "mrr_after": mrr_of(after), "first_before": before.count(1),
                   "first_after": after.count(1), "better": sum(a < b for a, b in zip(after, before)),
                   "worse": sum(a > b for a, b in zip(after, before))}
        log.info("rerank %s: %s", name, summary)
        out[name] = {"summary": summary, "rows": rows}
    got = tuple(out[n]["summary"][k] for n in sets for k in ("mrr_before", "mrr_after", "better", "worse"))
    if got != (0.922, 0.906, 1, 1, 0.613, 0.634, 5, 4):
        raise ValueError(f"rerank numbers changed: {got}; the frame quotes 0.922 -> 0.906 (1 better, 1 worse) and "
                         "0.613 -> 0.634 (5 better, 4 worse)")
    return out


def revisions(ce):
    plain = {r["id"]: r["text"] for r in REVISIONS}
    dated = {r["id"]: f"{r['date']}: {r['text']}" for r in REVISIONS}
    cases = [("no dates", REVISION_QUERY, plain),
             ("dates in the chunks", REVISION_QUERY, dated),
             ("dates, and today in the question", f"Today is 2026-12-02. {REVISION_QUERY}", dated),
             ("dates, and a today before rev 4 existed", f"Today is 2023-01-01. {REVISION_QUERY}", dated)]
    out = []
    for label, q, docs in cases:
        s = ce.predict([(q, docs["rev 2"]), (q, docs["rev 4"])], show_progress_bar=False)
        out.append({"case": label, "question": q, "rev 2": round(float(s[0]), 2), "rev 4": round(float(s[1]), 2),
                    "winner": "rev 4" if s[1] > s[0] else "rev 2"})
        log.info("revisions %-42s rev 2 %+.2f  rev 4 %+.2f  -> %s", label, s[0], s[1], out[-1]["winner"])
    if [c["winner"] for c in out] != ["rev 2", "rev 2", "rev 4", "rev 4"]:
        raise ValueError(f"revision winners changed: {[c['winner'] for c in out]}; the date frame quotes 2, 2, 4, 4")
    return out


def timing(ce, previous):
    if previous and "timing" in previous:
        log.info("timing kept from %s", previous["timing"]["source"])
        return previous["timing"]
    pairs = [(OWN_WORDS_QUERIES[0][0], CHUNKS[i % len(CHUNKS)]) for i in range(100)]
    ce.predict(pairs[:8], show_progress_bar=False)
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        ce.predict(pairs, batch_size=32, show_progress_bar=False)
        ts.append((time.perf_counter() - t0) * 1e3)
    ms = float(np.median(ts))
    t = {"source": f"measured by l42_cross_encoder.py on {time.strftime('%Y-%m-%d %H:%M')}, median of 5",
         "pairs_ms": round(ms), "n_pairs": 100, "hours_per_million": round(ms / 100 * 1e6 / 1e3 / 3600, 1)}
    log.info("timing: %s", t)
    return t


def reranker_input(ce):
    tok = ce.tokenizer(REVISION_QUERY, REVISIONS[1]["text"])
    pieces = ce.tokenizer.convert_ids_to_tokens(tok["input_ids"])
    seg = list(tok["token_type_ids"])
    score = round(float(ce.predict([(REVISION_QUERY, REVISIONS[1]["text"])], show_progress_bar=False)[0]), 2)
    n_params = int(sum(p.numel() for p in ce.model.parameters()))
    log.info("input: %d tokens, score %.2f, %d parameters", len(pieces), score, n_params)
    return {"tokens": pieces, "segments": seg, "score": score, "n_params": n_params}


def fig_rerank_gain(rows):
    fig, ax = plt.subplots(figsize=(2.3, 2.45))   # drawn at slot size: 0.50 column
    for y, r in enumerate(rows):
        b, a = r["dense_rank"], r["reranked_rank"]
        colour = GREEN if a < b else ARM_RED if a > b else GREY
        if a != b:
            ax.annotate("", xy=(a, y), xytext=(b, y), arrowprops=dict(arrowstyle="->", color=colour, lw=1.1))
        ax.scatter([b], [y], s=14, color="white", edgecolor=colour, lw=0.9, zorder=3)
        ax.scatter([a], [y], s=14, color=colour, zorder=4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["target"] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xticks([1, 3, 5, 7, 9])
    ax.set_xlim(0.5, 10.3)
    ax.set_xlabel("rank of the answer (1 = first)")
    ax.set_ylabel("the answer chunk", fontsize=7)
    ax.set_title("own-words questions. Open dot: embeddings;\nfilled dot: after the cross-encoder", fontsize=7)
    save(fig, "l42_19_rerank_gain")


def fig_reranker_input(inp):
    toks, seg = inp["tokens"], inp["segments"]
    fig, ax = plt.subplots(figsize=(5.0, 1.5))   # drawn at slot size: 0.92 width
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    x, y, row_h = 0.5, 27.0, 5.6
    for t, s in zip(toks, seg):
        w = 1.25 * len(t) + 2.0
        if x + w > 99.5:
            x, y = 0.5, y - row_h
        special = t in ("[CLS]", "[SEP]")
        face = "#DDDDDD" if special else ("#D6E0F5" if s == 0 else "#FDEFC6")
        edge = GREY if special else (ARM_BLUE if s == 0 else ARM_ORANGE)
        ax.text(x + w / 2, y, t, ha="center", va="center", fontsize=5.6, family="monospace",
                bbox=dict(boxstyle="round,pad=0.18", fc=face, ec=edge, lw=0.6))
        x += w + 0.4
    y_low = y - 9.0
    ax.text(0.5, y_low + 1.6, "blue: the question (segment 0)", color=ARM_BLUE, fontsize=6.2, fontweight="bold",
            va="center")
    ax.text(0.5, y_low - 1.6, "orange: the chunk (segment 1)", color="#B07800", fontsize=6.2, fontweight="bold",
            va="center")
    ax.annotate("", xy=(46, y_low), xytext=(39.5, y_low), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.0))
    ax.text(47, y_low, f"6 layers, {inp['n_params'] / 1e6:.1f}M weights,\nattention across all {len(toks)} tokens",
            fontsize=6.2, va="center", color="#333333")
    ax.annotate("", xy=(86, y_low), xytext=(80, y_low), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.0))
    ax.text(91, y_low, f"{inp['score']:.2f}", fontsize=8, fontweight="bold", color=ARM_RED, va="center",
            ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=ARM_RED, lw=0.8))
    ax.text(96, y_low, "one number:\nhigher = more\nrelevant", fontsize=5.6, color=GREY, va="center")
    save(fig, "l42_20_reranker_input")


def main():
    previous = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else None
    log.info("loading %s and %s", CE_NAME, BI_NAME)
    ce = CrossEncoder(CE_NAME)
    bi = SentenceTransformer(BI_NAME)
    chunk_vecs = bi.encode([f"passage: {c}" for c in CHUNKS], normalize_embeddings=True, show_progress_bar=False)
    record = {"model": CE_NAME, "top_reranked": TOP,
              "rerank": rerank_both_sets(ce, bi, chunk_vecs),
              "revisions": revisions(ce),
              "timing": timing(ce, previous),
              "input": reranker_input(ce)}
    OUT.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info("wrote %s", OUT)
    fig_rerank_gain(record["rerank"]["in the user's own words"]["rows"])
    fig_reranker_input(record["input"])


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    log.info("done in %.0f s", time.perf_counter() - t0)
