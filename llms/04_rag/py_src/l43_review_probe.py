"""Review probe for deck 10 (10_rag_generation_eval), 2026-12-02: real model calls in place of the deck's hand-written
model outputs, plus the score-floor check. Findings: llms/04_rag/10_rag_generation_eval_REVIEW.md.

Run (~60 s, about $0.003, 35 calls):  ./ma/.venv/Scripts/python.exe llms/04_rag/py_src/l43_review_probe.py
Writes results/l43_review_probe.json (replies) and appends to results/l43_calls.jsonl (cost ledger).
"""
# Prompts fixed before the first call:
#   HyDE: Gao et al. 2022 wording; back-questions: the Ragas paper's wording; eval questions: slide 49's wording;
#   grounded answer: slide 14's contract, on the context the retriever returned, before and after the filter.
import json, logging, os, sys, time
from pathlib import Path
os.environ["USE_TF"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "llms" / "04_rag" / "py_src"
sys.path.insert(0, str(SRC))
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import l43_data as D
from l41_data import CHUNK_LABELS, tokenize
from l42_data import bm25_scores, ranks_from_scores

LEDGER = REPO / "llms" / "04_rag" / "results" / "l43_calls.jsonl"
OUT = REPO / "llms" / "04_rag" / "results" / "l43_review_probe.json"
load_dotenv(REPO / ".env")
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], max_retries=3, timeout=120)
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(REPO / "logs" / "l43_review_probe.log", encoding="utf-8")])
log = logging.getLogger("l43_review_probe")


def say(*parts):
    log.info(" ".join(str(p) for p in parts))


MINI, TERRA = "openai/gpt-4o-mini", "openai/gpt-6.1-terra"
total, rec = 0.0, {}


def ask(model, prompt, label, temperature=0):
    global total
    extra = {"provider": {"order": ["openai"], "allow_fallbacks": False, "require_parameters": True}, "usage": {"include": True}}
    req = {"model": model, "max_tokens": 600, "extra_body": extra, "messages": [{"role": "user", "content": prompt}]}
    if model == MINI:
        req["temperature"] = temperature
    else:
        extra["reasoning"] = {"effort": "low"}
    r = client.chat.completions.create(**req)
    if not r.choices or not r.choices[0].message.content:
        raise RuntimeError(f"{label}: empty reply {r}")
    cost = r.usage.cost
    total += cost
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": f"l43_review_probe:{label}", "model": model,
                            "provider": "openai", "cost": cost, "prompt_tokens": r.usage.prompt_tokens,
                            "completion_tokens": r.usage.completion_tokens}) + "\n")
    text = r.choices[0].message.content.strip()
    rec.setdefault(label, []).append({"model": model, "reply": text})
    return text


m = SentenceTransformer("intfloat/multilingual-e5-small")
CV = m.encode([f"passage: {c}" for c in D.CORPUS], normalize_embeddings=True, show_progress_bar=False)
docs = [tokenize(c) for c in D.CORPUS]
enc = lambda s, p="query": m.encode([f"{p}: {s}"], normalize_embeddings=True, show_progress_bar=False)[0]
lab = CHUNK_LABELS + ["rev.2 (2019)", "rev.4 (2024)"]
dr = lambda q: ranks_from_scores(CV @ enc(q))
br = lambda q: ranks_from_scores(bm25_scores(q, docs))

say("== 1. score floor: top query-chunk cosine")
ans = [a for _, _, a in D.EVAL_SET] + [c for _, c, _ in D.EVAL_SET] + [D.COLD_OPEN_QUERY]
noans = ["How many people work at the factory?", "What is the salary of a line operator?", "Who is the factory's director?",
         "What time does the canteen open?", "How much does a wheel of Lori cheese cost?", "What is the capital of Armenia?",
         "How do I reset my email password?", "Which supplier delivers the packaging film?"]
for n, qs in (("answerable", ans), ("not in the corpus", noans)):
    t = sorted(round(float((CV @ enc(q)).max()), 3) for q in qs)
    say("  ", n, len(qs), "min", t[0], "median", t[len(t) // 2], "max", t[-1], t)
S = CV @ CV.T
iu = np.triu_indices(len(CV), 1)
say("   chunk-chunk cosine over all pairs: min %.3f median %.3f" % (S[iu].min(), np.median(S[iu])))

say("== 2. HyDE with real models")
q = D.HYDE_QUERY
shared = lambda t: sorted(set(tokenize(t)) & set(docs[D.IDX_CELLAR]))
say("   hand-written shares", shared(D.HYDE_DOCUMENT), "ranks dense", dr(D.HYDE_DOCUMENT)[D.IDX_CELLAR], "bm25", br(D.HYDE_DOCUMENT)[D.IDX_CELLAR])
b = bm25_scores(q, docs)
say("   question: dense", dr(q)[D.IDX_CELLAR], "bm25", br(q)[D.IDX_CELLAR], "zero-score chunks:", [lab[i] for i in np.where(b == 0)[0]])
for model in (MINI, TERRA):
    t = ask(model, f"Please write a passage to answer the question.\nQuestion: {q}\nPassage:", "hyde")
    say("  ", model, "| dense", dr(t)[D.IDX_CELLAR], "| bm25", br(t)[D.IDX_CELLAR], round(float(bm25_scores(t, docs)[D.IDX_CELLAR]), 3), "| shares", shared(t), "|", t[:260].replace("\n", " "))

say("== 3. answer relevance with real back-questions")
qv = enc(D.AR_QUESTION)
for name, a in (("good", D.AR_GOOD_ANSWER), ("vague", D.AR_VAGUE_ANSWER), ("cold-open answer", D.COLD_OPEN_ANSWER)):
    qs = [ask(MINI, f"Generate a question for the given answer.\nanswer: {a}", f"back:{name}", temperature=1) for _ in range(3)]
    sims = [round(float(qv @ enc(x)), 3) for x in qs]
    say("  ", name, "mean", round(float(np.mean(sims)), 3), sims, qs)

say("== 4. eval questions from a real generator")
r1d, r1b, ov = [], [], []
for gold, copied, asked in D.EVAL_SET:
    t = ask(MINI, f"Write one question that this passage answers. Return only the question.\n\nPassage: {D.CORPUS[gold]}", "evalq")
    w = set(tokenize(t))
    ov.append(len(w & set(docs[gold])) / len(w))
    r1d.append(int(dr(t)[gold])); r1b.append(int(br(t)[gold]))
    say("  ", gold, r1b[-1], r1d[-1], t)
say("   overlap share", round(float(np.mean(ov)), 3), "recall@1 bm25", r1b.count(1), "/8 dense", r1d.count(1), "/8")
r1d, r1b = [], []
for gold, copied, asked in D.EVAL_SET:
    t = ask(MINI, "Ask as a factory worker who has never read this document would ask, using none of its technical terms. "
                  f"Return only the question.\n\nPassage: {D.CORPUS[gold]}", "evalq_paraphrase")
    r1d.append(int(dr(t)[gold])); r1b.append(int(br(t)[gold]))
    say("   paraphrase", gold, r1b[-1], r1d[-1], t)
say("   recall@1 bm25", r1b.count(1), "/8 dense", r1d.count(1), "/8")

say("== 5. grounded answer, slide 14's contract")
R4 = "(rev.4, 2024) The Lori press starts at 2.5 bar, raised to 3.2 bar after twenty minutes."
R2 = "(rev.2, 2019) The Lori press is held at 2.5 bar throughout."
P0 = "The Lori press operates at 2.5 bar during the first pressing stage."
head = ('Answer using ONLY the passages below.\nAfter every sentence, cite the passage id, like [3].\nIf the passages do not contain the answer, '
        'reply exactly:\n"I do not know from the documents I have."\n\n')
top5 = [D.CORPUS[i] for i in np.argsort(-(CV @ enc(D.COLD_OPEN_QUERY)))[:5]]
ctx = {
    "contract, rev4+rev2 (slide 14)": head + f"[1] {R4}\n[2] {R2}\n\nQuestion: {D.COLD_OPEN_QUERY}",
    "contract, filtered": head + f"[1] {R4}\n[2] {P0}\n\nQuestion: {D.COLD_OPEN_QUERY}",
    "naive, measured top 5": "Answer the question using the context.\n\nContext:\n" + "\n".join(top5) + f"\n\nQuestion: {D.COLD_OPEN_QUERY}",
    "naive, top 5 without dates": "Answer the question using the context.\n\nContext:\n" + "\n".join(
        t.replace("Press manual revision 2, issued 2019: the", "The").replace("Press manual revision 4, issued 2024: the", "The") for t in top5)
        + f"\n\nQuestion: {D.COLD_OPEN_QUERY}",
}
for n, p in ctx.items():
    for model in (MINI, TERRA):
        say("  ", n, "|", model, "|", ask(model, p, f"answer:{n}").replace("\n", " "))
OUT.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
say("total $%.5f, %d calls" % (total, sum(len(v) for v in rec.values())))
