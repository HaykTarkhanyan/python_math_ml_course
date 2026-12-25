"""Assemble and execute 11_news_search/notebooks/2_search_and_answer.ipynb: Weaviate, three searches, reranking, prompt
assembly, answers with sources, the agent (video 11).

Needs the data files, OPENROUTER_API_KEY in the repository's .env, and a running Weaviate: on Windows start it in WSL
(11_news_search/README.md) and set NEWS_SEARCH_WEAVIATE=local; on Linux and Colab the notebook starts its own.
The reranker needs a GPU; without one it reads data/rerank_scores.json, which nobody has made yet (DECISIONS #142).

Run with the project venv (builds, executes, exports HTML; about 6 min on the laptop, about $0.01;
--markdown-only refreshes the text in seconds):
    ./ma/.venv/Scripts/python.exe llms/04_rag/py_src/build_news_search_nb2.py
"""
from news_search_nb_tools import build, code, md

md(r"""
# Search a year of news, part 2: from a question to an answer

*Video 11.*

Notebook 1 cut 20,548 articles into 25,797 chunks. Now we search in them and let a model answer.

1. **The model alone** (1), and **the test** we will use to judge every search (2).
2. **Weaviate** (3), then three ways to search: **by words** (4), **by meaning** (5), **both** (6), and a **reranker** (7).
3. **The prompt, piece by piece** (8), and **the answer with its sources** (9).
4. **An agent** that does the searching itself (10).

After every new search we ask the same question: did the score go up? If not, we leave the new part out.

> **Running it.** On Colab: Runtime, Change runtime type, T4 GPU, then run the first cell and upload `news_data.zip`.
> On a laptop see `README.md`. Answers change a little from run to run.
""")
md("## 0. Setup")
code(r"""
# Colab only, ~3 min: get the project, the data and the key. On a laptop this cell does nothing.
import os
import sys

if "google.colab" in sys.modules:
    from google.colab import files, userdata

    # 1. the project folder
    !git clone -q --depth 1 --filter=blob:none --sparse https://github.com/HaykTarkhanyan/python_math_ml_course.git
    !cd python_math_ml_course && git sparse-checkout set llms/04_rag/11_news_search
    %cd python_math_ml_course/llms/04_rag/11_news_search/notebooks

    # 2. the packages that Colab does not have
    !pip install -q weaviate-client==4.25.1 tiktoken==0.14.0 python-dotenv==1.1.1

    # 3. the articles (not in git) and the key (the key icon on the left)
    files.upload()                       # choose news_data.zip
    !unzip -q -o news_data.zip -d ../data
    os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")
""")
code(r"""
# ~20 s
import inspect
import json
import logging
import time
from pathlib import Path

os.environ["HF_HUB_VERBOSITY"] = "error"
if os.name == "nt":
    os.environ["NEWS_SEARCH_WEAVIATE"] = "local"      # on Windows, Weaviate runs in WSL (README.md)

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Code, display

sys.path.insert(0, str(Path("../src").resolve()))
from news_search import agent, config, data, embedding, evaluate, ledger, llm, pipeline, prompt, reranking, search, store
from news_search.tokens import chat_tokens

logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout, force=True)
logging.getLogger("news_search").setLevel(logging.INFO)
RED, BLUE, ORANGE = "#D90012", "#0033A0", "#F2A800"


def show(function):
    # print a function's real source from the project
    display(Code(inspect.getsource(function), language="python"))


def print_hits(hits, count=5):
    for rank, hit in enumerate(hits[:count], start=1):
        print(f"{rank}. {hit['score']:7.3f}  {hit['published'][:10]}  {hit['title'][:90]}")


client = llm.make_client()
spent_before = sum(entry["cost"] for entry in ledger.read_ledger())
print("chat model:", config.CHAT_MODEL, "| embedder:", config.EMBEDDER, "| device:", embedding.pick_device())
""")

md(r"""
## 1. The model alone

"When was Liparit Drmeyan dismissed from his post?" A question from Infocom's staff. No search, no articles.
""")
code(r"""
# ~5 s
question = "Ե՞րբ է Լիպարիտ Դրմեյանը ազատվել զբաղեցրած պաշտոնից։"

reply, cost = llm.call_model(client, [{"role": "user", "content": question}], label="alone")
print(reply.content)
print(f"\n${cost:.5f}")
""")
md(r"""
Whatever it says, nothing here can be checked. The answer is one sentence in one of our articles, and the model has not
seen it.

## 2. The test: real questions with known answers

Infocom's staff wrote questions and linked the articles that answer them. That gives us a test for every search we build.
We look at it first, before any search exists.
""")
code(r"""
questions = data.load_questions("staff")
print(len(questions), "questions from the staff\n")

for item in questions[:6]:
    print(f"{len(item['expected']):2} right articles | {item['question'][:110]}")

print("\nright articles per question:", sorted(len(item["expected"]) for item in questions))
""")
md("Some questions have one right article, some have many. One question is scored like this:")
code("show(evaluate.score_question)")
code(r"""
# by hand: the search returned five articles, the staff linked three (one of them was never found)
found = ["a", "B", "c", "D", "e"]
expected = {"B", "D", "X"}

print(evaluate.score_question(found, expected))
""")
md(r"""
- **hit@10** is 1: at least one right article is in the first ten.
- **recall@10** is 2/3: two of the three right articles are there.
- **reciprocal rank** is 1/2: the first right one is in second place. The average over all questions is the **MRR**.

The staff did not link every good article, so a good result can count as a miss. Compare the searches with each other,
and do not read the numbers as "percent correct".

## 3. Weaviate

Weaviate is a vector database: it keeps the text, the vector and the date of every chunk together, and builds an index
for each kind of search.
""")
code(r"""
weaviate_client = store.start_weaviate()
print("Weaviate", weaviate_client.get_meta()["version"], "is running")
""")
md("A **collection** is like a table. We say which fields a chunk has and which of them can be searched:")
code("show(store.create_collection)\nshow(store.chunk_to_object)")
code(r"""
# ~1-2 min: send all chunks and their vectors
chunks = data.load_chunks()
vectors = data.load_vectors()

collection = store.create_collection(weaviate_client)
seconds = store.fill_collection(collection, chunks, vectors)
print(f"{len(chunks):,} chunks stored in {seconds:.0f} s")
""")
md("One stored chunk, as Weaviate returns it:")
code(r"""
item = collection.query.fetch_objects(limit=1, include_vector=True).objects[0]

for name, value in item.properties.items():
    print(f"{name:10} {str(value)[:90]}")
vector = item.vector["default"]
print(f"{'vector':10} {len(vector)} numbers: {[round(number, 3) for number in vector[:5]]} ...")
""")

md(r"""
## 4. Search by words

BM25 from video 08: count the question's words in every chunk; rare words count more. Weaviate has it built in.
""")
code("show(search.keyword_search)")
code(r"""
hits = search.keyword_search(collection, question, field="text")
print_hits(hits)
""")
md(r"""
Armenian endings are a problem: «կառավարություն» and «կառավարության» are two different words for BM25. A crude cure is
to compare only the first five letters.
""")
code(r"""
for text in ("Կառավարության որոշումը", "կառավարությունը որոշել է"):
    print(f"{text:28} -> {store.word_starts(text)}")
""")
md("Does it help? This is what the test is for.")
code(r"""
show(evaluate.score_search)
results = {}


def score(name, search_function):
    averages, rows = evaluate.score_search(search_function, questions)
    results[name] = {"averages": averages, "rows": rows}
    print(f"{name:28}", "  ".join(f"{metric} {value:.2f}" for metric, value in averages.items()))


score("words, whole", lambda text: search.keyword_search(collection, text, limit=200, field="text"))
score("words, first 5 letters", lambda text: search.keyword_search(collection, text, limit=200))
""")

md(r"""
## 5. Search by meaning

The chunks already have their vectors. The question has to go through the same model, ATE-2.
""")
code("show(embedding.embed_questions)")
code(r"""
# ~10 s, plus a 2.2 GB download the first time
embedder = embedding.load_embedder()

started = time.time()
question_vector = embedding.embed_questions(embedder, [question])[0]
print(f"{len(question_vector)} numbers in {time.time() - started:.2f} s:", question_vector[:5].round(3), "...")
""")
code(r"""
show(search.vector_search)

hits = search.vector_search(collection, question_vector)
print_hits(hits)
""")
md("Now the test. We embed all questions once and keep the vectors.")
code(r"""
# ~20 s without a GPU
texts = [item["question"] for item in questions]
vector_of = dict(zip(texts, embedding.embed_questions(embedder, texts)))

score("meaning (ATE-2)", lambda text: search.vector_search(collection, vector_of[text], limit=200))
""")
md(r"""
A big step: a right article is in the first ten for 78% of the questions, against 37% by words (run of 24 Dec).

### Does the small word matter?

ATE-2 was trained with `query: ` in front of every question. What if we forget it? There is no error, so we measure:
""")
code(r"""
# ~20 s without a GPU
without_prefix = dict(zip(texts, embedder.encode(texts, normalize_embeddings=True)))

score("ATE-2 without 'query: '", lambda text: search.vector_search(collection, without_prefix[text], limit=200))
""")
md(r"""
Less than you might expect: in the run of 24 Dec four questions got worse, one got better, the rest did not change. With
46 questions that can be luck. We keep the word anyway: it costs nothing, and the model was trained with it.

### Where each one wins
""")
code(r"""
by_words = results["words, first 5 letters"]["rows"]
by_meaning = results["meaning (ATE-2)"]["rows"]
table = pd.DataFrame({
    "question": [row["question"][:80] for row in by_words],
    "place by words": [row["first_rank"] or 999 for row in by_words],
    "place by meaning": [row["first_rank"] or 999 for row in by_meaning],
})
table["difference"] = table["place by words"] - table["place by meaning"]

print("place of the first right article (999: not in the first 200 chunks)")
ordered = table.sort_values("difference")
display(pd.concat([ordered.head(3), ordered.tail(3)]).reset_index(drop=True))
""")
md(r"""
### Dates

"What happened in June?" is not about meaning. The date is a field, so we filter by it, and Weaviate filters **before**
it searches.
""")
code(r"""
show(search.date_filter)

june = search.date_filter("2026-06-01", "2026-06-30")
topic = embedding.embed_questions(embedder, ["Երևանում երթևեկության փոփոխություններ"])[0]
print_hits(search.vector_search(collection, topic, filters=june))
""")

md(r"""
## 6. Both at once

Weaviate runs both searches and merges the lists. Two ways to merge (video 09): by **rank**, or by **rescaled score**.
""")
code("show(search.hybrid_search)")
code(r"""
from weaviate.classes.query import HybridFusion

for fusion, fusion_name in ((HybridFusion.RANKED, "ranks"), (HybridFusion.RELATIVE_SCORE, "scores")):
    for alpha in (0.5, 0.75):
        score(
            f"hybrid, {fusion_name}, alpha {alpha}",
            lambda text: search.hybrid_search(collection, text, vector_of[text], limit=200, alpha=alpha, fusion=fusion),
        )
""")

md(r"""
On 24 Dec no mix beat ATE-2 alone. The best one tied it, and the more weight the words got, the worse it became: here the
keyword list is much weaker, and merging gives a weak list a vote (video 09). Our rule was "keep it only if the score goes
up", so hybrid stays out. With part numbers or rare names in the questions this could turn around.

## 7. The reranker: a careful second look

ATE-2 embedded the chunks before it knew the question. The reranker reads the question and one chunk **together**, so it
can judge better, but it needs one run per chunk. So it only reads the 50 best chunks of a search.
""")
code("show(reranking.rerank)")
md("How much could it gain at most? It can only reorder what the search found:")
code(r"""
found_somewhere = []
for item in questions:
    pool = search.vector_search(collection, vector_of[item["question"]], limit=config.RERANK_POOL)
    right = set(evaluate.article_order(pool)) & set(item["expected"])
    found_somewhere.append(len(right) / min(10, len(item["expected"])))

now = results["meaning (ATE-2)"]["averages"]["recall@10"]
best = sum(min(1, share) for share in found_somewhere) / len(found_somewhere)
print(f"recall@10 now: {now:.2f}, with a perfect reranker: {best:.2f}")
""")
code(r"""
# With a GPU the scores are computed live. Without one they come from a saved file, if somebody has made it.
scores_path = config.DATA_DIR / "rerank_scores.json"
if embedding.pick_device() == "cuda":
    reranker = reranking.load_reranker()


def reranked(text):
    pool = search.vector_search(collection, vector_of[text], limit=config.RERANK_POOL)
    if embedding.pick_device() == "cuda":
        return reranking.rerank(reranker, text, pool)
    return sorted(pool, key=lambda hit: -saved_scores[text][str(hit["chunk"])])


if embedding.pick_device() == "cuda" or scores_path.exists():
    saved_scores = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() else {}
    score("ATE-2, then reranker", reranked)
else:
    print("not measured yet: it needs a GPU")
""")
md("### Everything we measured")
code(r"""
summary = pd.DataFrame({name: result["averages"] for name, result in results.items()}).T
display(summary.style.format("{:.2f}"))

ordered = summary.sort_values("recall@10")
best_name = ordered.index[-1]
figure, axis = plt.subplots(figsize=(9, 0.45 * len(ordered) + 1))
bars = axis.barh(ordered.index, ordered["recall@10"], color=[RED if name == best_name else BLUE for name in ordered.index])
axis.bar_label(bars, fmt="%.2f", padding=3)
axis.set_title(f"recall@10 on {len(questions)} staff questions")
axis.spines[["top", "right"]].set_visible(False)
axis.margins(x=0.1)
figure.tight_layout()
plt.show()
""")
code(r"""
# is a difference real, or luck? count the questions that changed
base = results["meaning (ATE-2)"]["rows"]
for name, result in results.items():
    if name == "meaning (ATE-2)":
        continue
    better = sum(new["recall"] > old["recall"] for new, old in zip(result["rows"], base))
    worse = sum(new["recall"] < old["recall"] for new, old in zip(result["rows"], base))
    print(f"{name:28} against ATE-2: better on {better:2}, worse on {worse:2}, same on {len(base) - better - worse}")
""")

md(r"""
## 8. The prompt, piece by piece

The search gives a ranked list of chunks. The model reads one text. Everything between the two is our decision, so we
make each one by hand first.
""")
code(r"""
question = "Ի՞նչ ապրանքների ներմուծում է Ռուսաստանը սահմանափակել Հայաստանից։"
question_vector = embedding.embed_questions(embedder, [question])[0]
hits = search.vector_search(collection, question_vector, limit=config.RERANK_POOL)
print_hits(hits, 10)
""")
md("**Decision 1: one chunk per article.** A long article can fill several places in the list with nearly the same text.")
code(r"""
show(prompt.one_per_article)

articles = prompt.one_per_article(hits)
print(f"{len(hits)} chunks come from {len(articles)} articles")
""")
md("**Decision 2: how much?** We pay for every token, and more articles also mean more distraction.")
code(r"""
show(prompt.fit_budget)

running_total = 0
for rank, hit in enumerate(articles[:9], start=1):
    running_total += chat_tokens(hit["text"])
    inside = rank <= config.MAX_ARTICLES and running_total <= config.TOKEN_BUDGET
    print(f"{rank}. {chat_tokens(hit['text']):5} tokens, together {running_total:5}  {'in ' if inside else 'out'}  {hit['title'][:70]}")

chosen = prompt.fit_budget(articles)
print(f"\nlimits: {config.MAX_ARTICLES} articles, {config.TOKEN_BUDGET} tokens -> {len(chosen)} articles")
""")
md("**Decision 3: in what order?** Models read the two ends of a long prompt most reliably (video 10).")
code(r"""
show(prompt.best_at_the_ends)

place = {hit["article_id"]: rank for rank, hit in enumerate(chosen, start=1)}
in_order = prompt.best_at_the_ends(chosen)
print("place in the search:", [place[hit["article_id"]] for hit in in_order])
""")
md("**Decision 4: what does the model see of an article?** A number to cite, the headline, the date, the link, the text.")
code(r"""
show(prompt.format_article)

print(prompt.format_article(1, in_order[0])[:420], "...")
""")
md("**Decision 5: the rules.** Short, and each one is there for a reason.")
code("print(prompt.RULES)")
md(r"""
- *ONLY the articles below*: otherwise it fills gaps from memory.
- *the number after every fact*: so a reader can check.
- *disagree*: news changes, and two articles can both have been true on their day.
- *reply exactly*: a fixed sentence is easy to recognise in code.

Now all of it together, the exact text that goes to the model. In this saved copy we show only the beginning of every
article; set `FULL = True` to see everything.
""")
code(r"""
show(prompt.assemble)

FULL = False
text, sources = prompt.assemble(question, hits)

shown = text
if not FULL:
    for source in sources:
        body = source["text"].removeprefix(source["title"]).strip()
        shown = shown.replace(body, f"{body[:120]} ... ({len(body) - 120} more characters)")
print(shown)
print(f"\n=== {chat_tokens(text)} tokens, about ${chat_tokens(text) * 0.10 / 1e6:.5f} for reading them")
""")

md("## 9. The answer and its sources")
code(r"""
# ~5 s
def answer(question, **limits):
    hits = search.vector_search(
        collection, embedding.embed_questions(embedder, [question])[0], limit=config.RERANK_POOL)
    text, articles = prompt.assemble(question, hits, **limits)
    reply, cost = llm.call_model(client, [{"role": "user", "content": text}])
    return reply.content, articles, cost


reply_text, articles, cost = answer(question)
print(reply_text)
print()
for source in prompt.cited_sources(reply_text, articles):
    print(f"[{source['number']}] {source['title'][:90]} ({source['date']})\n    {source['url']}")
print(f"\n${cost:.5f}")
""")
md(r"""
Read the list of decision 2 again. The search also found the articles about **flowers** (place 8) and **dairy products**
(place 9), but our limit was six articles, so the model never saw them and the answer does not mention them. It is
correct, well cited, and incomplete, and nothing in it tells the reader so.

### Change one thing: only one article in the prompt
""")
code(r"""
# ~5 s
reply_text, articles, cost = answer(question, max_articles=1)
print(reply_text)
print(f"\n${cost:.5f}")
""")
md(r"""
Same model, same question. What it can say depends on what we put in front of it.

### A question from outside the archive

Our articles end in the first days of August 2026. "What did the government decide in November 2026?"
""")
code(r"""
# ~5 s
reply_text, articles, cost = answer("Ի՞նչ որոշումներ ընդունեց կառավարությունը 2026 թվականի նոյեմբերին։")
print(reply_text)
print("\nthe articles it was given:", [hit["published"][:10] for hit in articles])
""")
md(r"""
The search always returns something: the nearest articles, even if none is near. Only the rule in the prompt makes the
model say "it is not here".

## 10. The agent: let the model search

So far our code searched once. Now the model gets the search as a tool (video 05), writes its own queries, picks dates,
reads whole articles, and decides when it knows enough.
""")
code(r"""
print(json.dumps(agent.TOOL_SCHEMAS[0]["function"], indent=2))
show(agent.run_agent)
""")
code(r"""
# ~30 s: every step is printed
news = pipeline.NewsSearch(collection, embedder)


def find(query, date_from, date_to):
    return news.find(query, "vector", config.MAX_ARTICLES, date_from, date_to)


tools = agent.make_tools(find, news.read)
outcome = agent.run_agent(client, question, tools, verbose=True)
print()
print(outcome["answer"])
print(f"\n{outcome['steps']} steps, {len(outcome['calls'])} tool calls, ${outcome['cost']:.5f}, {outcome['seconds']:.0f} s")
""")
md("One search against the agent, on questions that have several right articles:")
code(r"""
# ~2 min
import re

several = [item for item in questions if 3 <= len(item["expected"]) <= 8][:5]
comparison = []
for item in several:
    expected = set(item["expected"])

    # 1. one search, one answer
    reply_text, articles, one_cost = answer(item["question"])
    given = {hit["article_id"] for hit in articles}

    # 2. the agent
    outcome = agent.run_agent(client, item["question"], tools)
    cited = set(re.findall(r"\[([^\]\s]+)\]", outcome["answer"] or ""))

    comparison.append({
        "question": item["question"][:60],
        "right articles": len(expected),
        "in the prompt": len(given & expected),
        "one search, $": one_cost,
        "cited by the agent": len(cited & expected),
        "tool calls": len(outcome["calls"]),
        "agent, $": outcome["cost"],
    })

display(pd.DataFrame(comparison).style.format({"one search, $": "{:.5f}", "agent, $": "{:.5f}"}))
""")
md(r"""
In the run of 24 Dec the agent was not simply better. On the first question one search brought none of the five right
articles, and the agent found two. On the last one a single search had all three, and the agent cited one. Every answer
cost 1.5 to 3 times more, still about a tenth of a cent. "Cited" is also a stricter count than "in the prompt".

### What no search can answer

"How many articles were about X?" The search returns ten articles whether there were ten or a thousand. Counting is a job
for the database:
""")
code(r"""
from weaviate.classes.query import Filter

word = "ձյուն"
found = collection.query.fetch_objects(
    filters=Filter.by_property("title").like(f"*{word}*"),
    limit=5000,
    return_properties=["article_id"],
)
print(f"articles with «{word}» in the headline:", len({item.properties["article_id"] for item in found.objects}))
""")
code(r"""
weaviate_client.close()
spent = sum(entry["cost"] for entry in ledger.read_ledger()) - spent_before
print(f"this whole notebook cost ${spent:.4f}")
""")
md(r"""
## Homework

1. Write five questions whose answers you know, find the right articles by hand, and score all the searches on them.
2. **Check the citations in code.** For every sentence with a number, ask the model a yes/no question: does article [n]
   say this? How many citations fail?
3. Give the agent a third tool, `count_articles(word, date_from, date_to)`, and ask it "how many" questions.
4. Change `MAX_ARTICLES` to 2 and to 15. When does the answer get better, and when only more expensive?
""")

if __name__ == "__main__":
    build("2_search_and_answer", cell_timeout=600)
