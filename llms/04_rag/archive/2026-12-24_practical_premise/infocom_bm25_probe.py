"""Probe: BM25 on the Infocom chunk file, against the two question sets with known articles. No model, no API.

About 30 s. Streams the corpus and keeps counts for question words only, so RAM use stays small.
Usage: python infocom_bm25_probe.py <infocom_rag folder>
"""
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(sys.argv[1])
started = time.time()
WORD = re.compile(r"\w+")


def slug(url):
    return url.rstrip("/").split("/")[-1]


def words(text, cut):
    found = WORD.findall(text.lower().replace("և", "եւ"))
    return [w[:cut] for w in found] if cut else found


# --- questions: Infocom staff's own sheet, and the curated 20
sets = {}
for name, pattern in (("staff sheet", "eval_set_infocom.json"), ("curated 20", "eval_set_important.json")):
    path = next((p for p in (ROOT / "Infocom" / pattern, ROOT / "Infocom/non_essential" / pattern) if p.exists()), None)
    if path is None:
        print("not found:", pattern)
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data["items"]
    if name == "staff sheet":
        print("staff sheet keys:", list(items[0]) if isinstance(items, list) else list(data))
    key = next(k for k in ("source_article_ids", 'expected_article_ids', "expected_article_ids", "article_ids", "expected") if k in items[0])
    sets[name] = [(q["question"], {str(a) for a in q[key]}) for q in items if q.get(key)]

questions = [(name, text, expected) for name, rows in sets.items() for text, expected in rows]
VARIANTS = {"title + body, whole words": (0, True), "title + body, first 5 letters": (5, True),
            "body only, whole words": (0, False)}
wanted = {cut: {w for _, text, _ in questions for w in words(text, cut)} for cut in (0, 5)}

# --- one pass over the corpus
articles, lengths = [], defaultdict(list)
postings = {name: defaultdict(list) for name in VARIANTS}
for number, line in enumerate((ROOT / "data/chunks.jsonl").open(encoding="utf-8")):
    chunk = json.loads(line)
    articles.append(slug(chunk["url"]))
    full = chunk["text"].removeprefix("passage: ")
    body = full.replace(chunk["title"], "", 1)
    for name, (cut, with_title) in VARIANTS.items():
        tokens = words(full if with_title else body, cut)
        lengths[name].append(len(tokens))
        for word, count in Counter(t for t in tokens if t in wanted[cut]).items():
            postings[name][word].append((number, count))
known = set(articles)
print(f"{len(articles)} chunks, {len(known)} articles, read in {time.time() - started:.0f} s")


def ranked_articles(name, text, k1=1.5, b=0.75):
    cut, _ = VARIANTS[name]
    average = sum(lengths[name]) / len(articles)
    scores = Counter()
    for word in words(text, cut):
        hits = postings[name].get(word, [])
        idf = math.log(1 + (len(articles) - len(hits) + 0.5) / (len(hits) + 0.5))
        for number, tf in hits:
            scores[number] += idf * tf / (k1 * (1 - b + b * lengths[name][number] / average) + tf)
    order, seen = [], set()
    for number, _ in scores.most_common():
        if articles[number] not in seen:
            seen.add(articles[number])
            order.append(articles[number])
    return order


for set_name in sets:
    rows = [(text, expected & known, len(expected)) for name, text, expected in questions if name == set_name]
    usable = [(text, found) for text, found, _ in rows if found]
    print(f"\n{set_name}: {len(rows)} questions with links, {sum(n for *_, n in rows)} links; "
          f"{len(usable)} questions have an article in this chunk file, {sum(len(f) for _, f in usable)} links")
    if not usable:
        continue
    for name in VARIANTS:
        hit1 = hit10 = recall = reciprocal = 0
        best = []
        for text, found in usable:
            order = ranked_articles(name, text)
            ranks = sorted(order.index(a) + 1 for a in found if a in order)
            first = ranks[0] if ranks else None
            best.append(first)
            hit1 += first == 1
            hit10 += first is not None and first <= 10
            recall += sum(r <= 10 for r in ranks) / min(10, len(found))
            reciprocal += 1 / first if first else 0
        n = len(usable)
        print(f"  {name:<30} hit@1 {hit1 / n:.2f}  hit@10 {hit10 / n:.2f}  recall@10 {recall / n:.2f}  "
              f"MRR {reciprocal / n:.2f}  best ranks {best}")
print(f"\n{time.time() - started:.0f} s")
