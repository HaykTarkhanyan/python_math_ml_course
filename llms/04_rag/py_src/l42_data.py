"""Shared data for the L42 (hybrid retrieval, reranking, indexes) figures.

Everything here extends the L41 cheese-factory corpus (`l41_data.CHUNKS`) so the running
example stays continuous. Nothing in l41_data.py is modified.

Four additions:

  EVAL_QUERIES   16 queries with a known target chunk, used to measure BM25 vs dense vs
                 hybrid. Written ONCE, before any measurement was run, and deliberately
                 not edited afterwards - the point of the set is to be a fair sample of
                 what a maintenance engineer types, not a set that produces a nice slide.
                 Written by Claude, and 14 of 16 reuse a word of their answer chunk.
  OWN_WORDS_QUERIES  the same 16 needs with no content word of the answer chunk (2026-12-02).
  RAMBLING       one long, realistic user question, used for the keyword-extraction
                 section.
  REVISIONS      two contradictory revisions of the same cheese-press procedure, used by
                 the reranking section.

Shared BM25 / RRF helpers live here too so every L42 script scores identically.
"""

import json
from pathlib import Path

import numpy as np

from l41_data import CHUNKS, tokenize

# --- the evaluation query set -----------------------------------------------------------
# (query text, index into CHUNKS, kind). `kind` is only a label for the plots.
EVAL_QUERIES = [
    ("What pressure should the press run at for Lori cheese?", 0, "keyword"),
    ("How warm is the room where the cheese matures?", 9, "paraphrase"),
    ("PRS-400", 8, "identifier"),
    ("Which press was taken out of service after the recall?", 14, "paraphrase"),
    ("How often should the hydraulic gauge be checked?", 1, "keyword"),
    ("At what temperature is the milk heated to kill bacteria?", 3, "paraphrase"),
    ("How long until the milk turns into curd?", 5, "paraphrase"),
    ("What protective equipment is needed for the knives?", 10, "keyword"),
    ("VAC-400", 17, "identifier"),
    ("Which press handles harder cheeses?", 15, "keyword"),
    ("brine tank temperature Lori", 2, "keyword"),
    ("Can we still buy spare parts for the PRS-410?", 16, "identifier"),
    ("Who calibrates the pressure gauges?", 13, "keyword"),
    ("What is the residual pressure when wheels are sealed?", 11, "keyword"),
    ("Are incoming deliveries checked for drug residues?", 12, "paraphrase"),
    ("How small are the pieces the curd is cut into?", 6, "paraphrase"),
]

# --- the same 16 needs, in the user's own words ----------------------------------------
# Added 2026-12-02 after the instructor's review: EVAL_QUERIES were written by an LLM (Claude) while drafting
# the deck, and 14 of 16 share a content word with their answer chunk, which flatters BM25. These were written
# by Claude, at the instructor's request, BEFORE any retrieval was measured on them, and are not edited after.
# The rule: the same need as EVAL_QUERIES[i], asked the way a worker who never read the manual would, with no
# content word (outside l42_keywords.STOPWORDS) that appears in the answer chunk. That is the strict end of
# vocabulary mismatch; real questions sit between the two sets. The answer chunk was visible while writing,
# which is the only way to keep its words out. Same order and targets as EVAL_QUERIES.
OWN_WORDS_QUERIES = [
    ("How hard do we squeeze the cheese at the start?", 0),
    ("How cold does it need to be where the wheels age?", 9),
    ("Which new machine took the place of the old one?", 8),
    ("Which machine did we stop using because of the safety problem a few years ago?", 14),
    ("How often do I have to look at the dial on the machine?", 1),
    ("How hot does it get heated to kill germs, and for how long?", 3),
    ("How long does it take to go solid?", 5),
    ("What do I put on my hands before using the blades?", 10),
    ("Which part of the factory sucks the air out instead of squeezing?", 17),
    ("Which machine should I use for the firm kinds?", 15),
    ("How cold is the salt water bath?", 2),
    ("Can we still order bits to fix one of the old machines, or has the vendor stopped selling them?", 16),
    ("Who checks that the dials show the right numbers?", 13),
    ("How much air is left in the bag when we wrap the cheese?", 11),
    ("Do we check the farm trucks for medicine before taking it in?", 12),
    ("How big should the chunks be when we chop it up?", 6),
]

# --- the rambling question (keyword-extraction section) ---------------------------------
# One utterance, written as a person would actually type it: an apology, a story about
# last week, and the real question in the middle. The distractor words ("maintenance",
# "gauge", "logged") are there because a real user mentions adjacent things, not because
# they were chosen to break anything.
RAMBLING = (
    "Sorry to bother you again. Last week the hydraulic gauge on line two was reading "
    "strangely during the second pressing stage and the operator logged it in the "
    "maintenance report. I could not find the number anywhere, so what pressure is the "
    "Lori press actually supposed to run at?"
)
RAMBLING_TARGET = 0

# The user's actual question: the last clause of RAMBLING, 11 words.
QUESTION_ONLY = RAMBLING[RAMBLING.index("what pressure"):]


def llm_replies():
    """{model id: verbatim reply} from the logged calls of l42_llm_keywords.py."""
    path = Path(__file__).resolve().parent.parent / "results" / "l42_llm_keywords.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["question"] != RAMBLING:
        raise ValueError("RAMBLING changed since the LLM calls; rerun l42_llm_keywords.py")
    return {r["model"]: r["reply"] for r in record["records"]}


# --- two contradictory revisions (reranking section) ------------------------------------
# Same wording as deck 10 (l43_data.REVISION_CHUNKS), with the ", issued YYYY" taken out of the text because deck 09
# keeps the date as a separate metadata field (the date frame adds it back on purpose). Changed 2026-12-02 (deck 10
# review Q26): deck 09 said rev 2 was "2.0 bar for the whole pressing cycle", deck 10 "2.5 bar". The check below
# keeps the two decks from drifting apart again.
REVISIONS = [
    {
        "id": "rev 2",
        "date": "2019-03-11",
        "text": "Press manual revision 2: the Lori press is held at 2.5 bar for the whole of the pressing stage.",
        "status": "superseded",
    },
    {
        "id": "rev 4",
        "date": "2024-06-02",
        "text": "Press manual revision 4: the Lori press starts at 2.5 bar and is raised to 3.2 bar after twenty "
                "minutes.",
        "status": "current",
    },
]


def _check_revisions_match_deck10():
    from l43_data import REVISION_CHUNKS
    for r, deck10 in zip(REVISIONS, REVISION_CHUNKS):
        year = r["date"][:4]
        if deck10.replace(f", issued {year}", "") != r["text"]:
            raise ValueError(f"deck 09 and deck 10 revision texts differ:\n  {r['text']}\n  {deck10}")


_check_revisions_match_deck10()
REVISION_QUERY = "What pressure should the Lori press run at?"

# --- scoring helpers --------------------------------------------------------------------
K1, B = 1.5, 0.75
RRF_K = 60  # the constant from Cormack, Clarke & Buettcher (2009)


def bm25_scores(query, docs_tokens, k1=K1, b=B):
    """BM25 over a token-list corpus.

    Uses the Lucene idf variant ln(1 + (N-n+0.5)/(n+0.5)), same as L41's figure code:
    Robertson's raw idf goes negative for common terms on a corpus this small.
    """
    n_docs = len(docs_tokens)
    avgdl = sum(len(d) for d in docs_tokens) / n_docs
    terms = tokenize(query)
    out = np.zeros(n_docs)
    for i, toks in enumerate(docs_tokens):
        norm = (1 - b) + b * len(toks) / avgdl
        s = 0.0
        for term in terms:
            tf = toks.count(term)
            if tf == 0:
                continue
            df = sum(1 for d in docs_tokens if term in d)
            idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            s += tf / (k1 * norm + tf) * idf
        out[i] = s
    return out


def ranks_from_scores(scores):
    """1-based rank per item, best score = rank 1. Ties broken by index (stable)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def rrf_fuse(rank_lists, k=RRF_K):
    """Reciprocal Rank Fusion: score(d) = sum_i 1 / (k + rank_i(d)). Higher is better."""
    rank_lists = [np.asarray(r) for r in rank_lists]
    return sum(1.0 / (k + r) for r in rank_lists)


def corpus_tokens():
    return [tokenize(c) for c in CHUNKS]
