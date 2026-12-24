"""Probe: on the 10 hazy Kargin questions, does retrieval find the sketch, and can gpt-4o-mini then name it?

About 1 min, about $0.15 (API only, no local model). Results: premise_probe.json next to this file.
"""
import csv
import json
import math
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import dotenv_values
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = Path("C:/Users/hayk_/OneDrive/Desktop/01_python_math_ml_course")
SKETCHES = REPO / "llms/03_tools_agents/07_kargin_agent/sketch_finder/data"
NOTES = Path("C:/Users/hayk_/OneDrive/Desktop/kargin_project/data/text_annotations")
EMBEDDERS = ["baai/bge-m3", "qwen/qwen3-embedding-8b", "openai/text-embedding-3-small", "google/gemini-embedding-2"]
READER = "openai/gpt-4o-mini"
WRAPPER = re.compile(r"^I remember a sketch but not its name: (.*) Which sketch is it\?$", re.S)

client = OpenAI(base_url="https://openrouter.ai/api/v1", timeout=60, max_retries=4,
                api_key=dotenv_values(REPO / ".env")["OPENROUTER_API_KEY"])
costs = Counter()
started = time.time()


def say(text):
    print(f"[{time.time() - started:4.0f}s] {text}", flush=True)


def cost_of(usage):
    return float((usage.model_dump() if usage else {}).get("cost") or 0)


def as_input(model, text, is_query):
    if model.startswith("google/"):
        return f"task: search result | query: {text}" if is_query else f"title: none | text: {text}"
    if model.startswith("qwen/") and is_query:
        return f"Instruct: Given a description of a comedy sketch, retrieve the sketch it describes\nQuery: {text}"
    return text


def embed(model, texts, is_query):
    inputs = [as_input(model, text, is_query) for text in texts]
    size = 1 if model.startswith("google/") else 32          # Gemini may merge a batch into one vector
    batches = [inputs[i:i + size] for i in range(0, len(inputs), size)]

    def one(batch):
        reply = client.embeddings.create(model=model, input=batch, encoding_format="float")
        if len(reply.data) != len(batch):
            raise RuntimeError(f"{model}: sent {len(batch)} texts, got {len(reply.data)} vectors")
        costs[model] += cost_of(reply.usage)
        return [item.embedding for item in sorted(reply.data, key=lambda item: item.index)]

    with ThreadPoolExecutor(16 if size == 1 else 6) as pool:
        vectors = np.array([vector for part in pool.map(one, batches) for vector in part], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def words(text):
    return re.findall(r"\w+", text.lower())


def bm25(query, docs_words, k1=1.5, b=0.75):
    average = sum(map(len, docs_words)) / len(docs_words)
    counts = [Counter(doc) for doc in docs_words]
    scores = np.zeros(len(docs_words))
    for term in words(query):
        n = sum(term in count for count in counts)
        idf = math.log(1 + (len(docs_words) - n + 0.5) / (n + 0.5))
        for i, count in enumerate(counts):
            tf = count[term]
            scores[i] += idf * tf / (k1 * (1 - b + b * len(docs_words[i]) / average) + tf)
    return scores


def rank_of(scores, ids, answer):
    """Worst rank among ties, so a zero score is not flattered. None when the answer is not in this index."""
    if answer not in ids:
        return None
    return int((scores >= scores[ids.index(answer)]).sum())


def chat(prompt, model=READER, max_tokens=200):
    reply = client.chat.completions.create(model=model, temperature=0, max_tokens=max_tokens,
                                           messages=[{"role": "user", "content": prompt}],
                                           extra_body={"usage": {"include": True}})
    costs[model] += cost_of(reply.usage)
    return reply.choices[0].message.content.strip()


def name_the_sketch(question, order, ids, texts, k=10):
    blocks = "\n\n".join(f"[sketch {ids[i]}]\n{texts[i]}" for i in order[:k])
    answer = chat("Below are sketches from a comedy show. Which one matches the memory? Reply with the sketch number "
                  f"only, or none if no sketch matches.\n\n{blocks}\n\nMEMORY\n{question}\n\nSKETCH NUMBER")
    found = re.findall(r"\d+", answer)
    return int(found[0]) if found else None


# --- data
rows = [r for r in csv.DictReader((SKETCHES / "kargin_sketches.csv").open(encoding="utf-8")) if not r["duplicate_of"]]
summaries = {}
for path in NOTES.glob("*.json"):
    note = json.loads(path.read_text(encoding="utf-8"))
    if note.get("annotation") and note.get("kargin_id") is not None:
        summaries[int(note["kargin_id"])] = note["annotation"]["summary_detailed_en"]
indexes = {
    "dialogue": [(int(r["sketch_id"]), r["dialogue"]) for r in rows if r["dialogue"].strip()],
    "summary": [(int(r["sketch_id"]), summaries[int(r["sketch_id"])]) for r in rows if int(r["sketch_id"]) in summaries],
}
all_questions = json.loads((SKETCHES / "questions.json").read_text(encoding="utf-8"))
hazy = [q for q in all_questions if q["kind"] == "hazy"]
quotes = [q for q in all_questions if q["kind"] == "quote"]
english = [WRAPPER.match(q["question"]).group(1) for q in hazy]
answers = [int(q["answer"]) for q in hazy]
say({name: len(docs) for name, docs in indexes.items()})

with ThreadPoolExecutor(10) as pool:
    armenian = list(pool.map(lambda text: chat("Translate into everyday Eastern Armenian. Reply with the translation "
                                               f"only.\n\n{text}", "google/gemini-3-flash-preview", 800), english))
say("questions translated")

results = {"ranks": {}, "reader": {}, "armenian_questions": armenian}

# --- BM25, no model
for index_name, docs in indexes.items():
    ids = [doc_id for doc_id, _ in docs]
    docs_words = [words(text) for _, text in docs]
    for language, asked in (("en", english), ("hy", armenian)):
        results["ranks"][f"bm25 | {index_name} | {language}"] = [
            rank_of(bm25(q, docs_words), ids, a) for q, a in zip(asked, answers)]
    if index_name == "dialogue":
        lines = [re.search(r'"(.+)"', q["question"]).group(1) for q in quotes]
        results["ranks"]["bm25 | dialogue | exact quotes"] = [
            rank_of(bm25(line, docs_words), ids, int(q["answer"])) for line, q in zip(lines, quotes)]


# --- embeddings: every (model, index) pair at the same time
def one_pair(pair):
    model, index_name = pair
    ids = [doc_id for doc_id, _ in indexes[index_name]]
    vectors = embed(model, [text for _, text in indexes[index_name]], is_query=False)
    similarity = embed(model, english + armenian, is_query=True) @ vectors.T
    say(f"{model} on {index_name} done")
    return model, index_name, ids, similarity


with ThreadPoolExecutor(8) as pool:
    pairs = list(pool.map(one_pair, [(m, i) for m in EMBEDDERS for i in indexes]))

jobs = []
for model, index_name, ids, similarity in pairs:
    texts = [text for _, text in indexes[index_name]]
    for language, asked, block in (("en", english, similarity[:len(hazy)]), ("hy", armenian, similarity[len(hazy):])):
        key = f"{model.split('/')[1]} | {index_name} | {language}"
        results["ranks"][key] = [rank_of(row, ids, a) for row, a in zip(block, answers)]
        if model in ("google/gemini-embedding-2", "baai/bge-m3"):
            jobs += [(key, q, np.argsort(-row), ids, texts) for q, row in zip(asked, block)]

# --- the cheap model reads the top 10 and names the sketch
with ThreadPoolExecutor(12) as pool:
    named = list(pool.map(lambda job: name_the_sketch(*job[1:]), jobs))
for (key, *_), sketch in zip(jobs, named):
    results["reader"].setdefault(key, []).append(sketch)

results["cost_usd"] = dict(costs)
results["answers"] = answers
(HERE / "premise_probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

print("\nrank of the right sketch for q11..q20 (None = sketch has no text in this index)")
for key, ranks in results["ranks"].items():
    top1 = sum(r is not None and r <= 1 for r in ranks)
    top10 = sum(r is not None and r <= 10 for r in ranks)
    print(f"{key:<46} first {top1:>2}  top-10 {top10:>2} of {len(ranks)}  {ranks}")
print(f"\n{READER} names the sketch from the top 10")
for key, sketches in results["reader"].items():
    right = sum(s == a for s, a in zip(sketches, answers))
    wrong = sum(s is not None and s != a for s, a in zip(sketches, answers))
    print(f"{key:<46} right {right:>2}  wrong sketch {wrong:>2}  none {len(sketches) - right - wrong:>2}")
print("\ncost $", {k: round(v, 4) for k, v in costs.items()}, "total", round(sum(costs.values()), 4))
say("finished")
