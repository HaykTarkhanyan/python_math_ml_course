"""Assemble and execute 11_news_search/notebooks/1_articles_and_chunks.ipynb: the articles, token counts, chunking (video 11).

Needs no GPU and no paid calls, only the data files (11_news_search/data/README.md). The second notebook covers the search
and the answers, and runs on Colab.

Run with the project venv (builds, executes, exports HTML; about 3 min; --markdown-only refreshes the text in seconds):
    ./ma/.venv/Scripts/python.exe llms/04_rag/py_src/build_news_search_nb1.py
"""
from news_search_nb_tools import build, code, md

md(r"""
# Search a year of news, part 1: the articles and their chunks

*Video 11.*

Before we build a search, we look at what we will search in. This notebook answers three questions:

1. **What do we have?** 20,546 Armenian news articles: how long, from when.
2. **How many tokens is that?** For the embedding model, which has a limit, and for the chat model, which we pay.
3. **How does an article become chunks?** Step by step, with the code that made the real ones.

The code lives in `src/news_search/`. `GUIDE.md` says which file to open when. No GPU and no paid calls here.
""")
md("## 0. Setup")
code(r"""
# ~10 s
import inspect
import os
import sys
from pathlib import Path

os.environ["HF_HUB_VERBOSITY"] = "error"      # no warning about downloading without an account

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Code, display

sys.path.insert(0, str(Path("../src").resolve()))
from news_search import chunking, config, data, eda, tokens

RED, BLUE, ORANGE = "#D90012", "#0033A0", "#F2A800"


def show(function):
    # print a function's real source from the project
    display(Code(inspect.getsource(function), language="python"))


def bar_chart(labels, values, title, x_label="", colors=BLUE):
    figure, axis = plt.subplots(figsize=(10, 3.8))
    bars = axis.bar([str(label) for label in labels], values, color=colors)
    axis.tick_params(axis="x", labelsize=8)
    axis.bar_label(bars, labels=[f"{value:,}" for value in values], fontsize=8, padding=2)
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("articles")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return axis


articles = data.load_articles()
chunks = data.load_chunks()
print(len(articles), "articles,", len(chunks), "chunks")
""")
md("## 1. One article\n\nEvery article has five fields. We will search in the text, and show the headline, the date and the link.")
code(r"""
article = articles[0]

for field, value in article.items():
    print(f"{field:11} {str(value)[:110]}")
""")
md(r"""
The text itself has a little structure: an empty line between paragraphs, and in some articles headings that start with
`##`. The chunking will use both.
""")
code(r"""
paragraphs = [article["text"].count("\n\n") + 1 for article in articles]
with_headings = sum("\n## " in "\n" + article["text"] for article in articles)

print("paragraphs in an article:", eda.describe(paragraphs))
print("articles with section headings:", with_headings, "of", len(articles))
""")
md(r"""
## 2. Two models, two kinds of tokens

A token is a piece of a word (video 01). Each model cuts text in its own way, so "how many tokens is this?" has no
answer until we say **for which model**. We need two answers:

- **ATE-2**, the embedding model, reads at most 512 tokens. This decides how long a chunk can be.
- **The chat model** charges per token. This decides how many articles we can afford to show it.
""")
code("show(tokens.embedder_tokens)\nshow(tokens.chat_tokens)")
code(r"""
# ~5 s the first time (downloads ATE-2's tokenizer, 17 MB)
examples = {
    "English": "The government approved the new budget yesterday.",
    "Armenian": "Կառավարությունը երեկ հաստատեց նոր բյուջեն։",
}

for language, sentence in examples.items():
    pieces = tokens.embedder_tokenizer().encode(sentence, add_special_tokens=False).tokens
    print(f"{language}: {len(sentence.split())} words, "
          f"{tokens.embedder_tokens(sentence)} ATE-2 tokens, {tokens.chat_tokens(sentence)} chat tokens")
    print("   ATE-2 sees:", " | ".join(pieces))
""")
md(r"""
ATE-2's count includes two special tokens, one at the start and one at the end: they take up room too.

Armenian puts endings on words, and that costs tokens. One word in five forms:
""")
code(r"""
forms = ["կառավարություն", "կառավարությունը", "կառավարության", "կառավարությունից", "կառավարություններում"]

for form in forms:
    pieces = tokens.embedder_tokenizer().encode(form, add_special_tokens=False).tokens
    chat_pieces = tokens.chat_tokens(form)
    print(f"{form:22} ATE-2: {len(pieces)} ({' | '.join(pieces)})   chat model: {chat_pieces}")
""")
md(r"""
ATE-2 knows the common forms of this word whole; the chat model needs four or five pieces for each. And for a keyword
search these are simply five different words. We come back to that in notebook 2.

## 3. All articles in numbers

We count every article once with both tokenizers.
""")
code("show(eda.count_articles)")
code(r"""
# ~20 s
rows = eda.count_articles(articles)
counts = pd.DataFrame(rows)

summary = {
    "characters": eda.describe(counts["characters"]),
    "words": eda.describe(counts["words"]),
    "ATE-2 tokens": eda.describe(counts["embedder_tokens"]),
    "chat tokens": eda.describe(counts["chat_tokens"]),
}
pd.DataFrame(summary).T.style.format("{:,}")
""")
code(r"""
print(f"ATE-2 tokens per word: {counts['embedder_tokens'].sum() / counts['words'].sum():.2f}")
print(f"chat tokens per word:  {counts['chat_tokens'].sum() / counts['words'].sum():.2f}")
""")
md(r"""
### Do the articles fit into ATE-2?

Everything after token 512 is ignored without any error. The red line is that limit.
""")
code(r"""
limit = config.MAX_CHUNK_TOKENS
starts = list(range(0, 1280, 128))                     # 512 is an edge between two bars
labels = [f"{start + 1}-{start + 128}" for start in starts] + ["more"]
bins = pd.cut(counts["embedder_tokens"], bins=starts + [1280, 10**9], labels=labels)
per_bin = bins.value_counts().reindex(labels)
colors = [BLUE if start < limit else ORANGE for start in starts] + [ORANGE]

axis = bar_chart(labels, list(per_bin), "Articles by length in ATE-2 tokens", "tokens in the article", colors)
axis.axvline(3.5, color=RED)
axis.text(3.6, per_bin.max() * 0.9, "512, ATE-2's limit", color=RED)
plt.show()

print(f"{eda.share_too_long(rows):.1%} of the articles are longer than {limit} tokens")
""")
code(r"""
too_long = counts[counts["embedder_tokens"] > limit]
lost = (too_long["embedder_tokens"] - limit).sum() / counts["embedder_tokens"].sum()

print(f"{len(too_long):,} articles would lose their end")
print(f"{lost:.1%} of all the text would never be searchable")
""")
md(r"""
What exactly gets lost? Here is one long article, and the place where ATE-2 would stop reading.
""")
code(r"""
example = next(article for article in articles if article["article_id"] == "10008843")
encoded = tokens.embedder_tokenizer().encode(example["text"])
last_character = encoded.offsets[limit - 2][1]          # the end of the last token that still fits

print(example["title"])
print(f"{len(encoded.ids)} tokens, {len(example['text'])} characters")
print(f"ATE-2 reads {last_character} characters, {last_character / len(example['text']):.0%} of the article")
print()
print("the last words it sees:  ...", example["text"][last_character - 70:last_character].replace("\n", " "))
print("the first it never sees:", example["text"][last_character:last_character + 70].replace("\n", " "), "...")
""")
md(r"""
Would a model with a bigger limit solve it? The share of articles that fit whole:
""")
code(r"""
for possible_limit in (256, 512, 1024, 2048, 8192):
    fits = (counts["embedder_tokens"] <= possible_limit).mean()
    print(f"limit {possible_limit:5}: {fits:6.1%} of the articles fit")
""")
md(r"""
Even then we would cut the long ones. One vector has to stand for the whole text, and a vector for ten topics points at
none of them (video 08).

### The shortest and the longest
""")
code(r"""
ordered = counts.sort_values("embedder_tokens")
title_of = {article["article_id"]: article["title"] for article in articles}

for name, part in (("shortest", ordered.head(3)), ("longest", ordered.tail(3))):
    print(name)
    for row in part.itertuples():
        print(f"   {row.embedder_tokens:6,} tokens  {title_of[row.article_id][:90]}")
""")
md("### From when are they?")
code(r"""
months = eda.articles_per_month(rows)

bar_chart(list(months), list(months.values()), "Articles per month")
plt.show()
""")
md(r"""
The last month is only a few days long. A question about September 2026 has no answer in this archive, and a good system
has to say so.

### Why not paste everything into the prompt?
""")
code(r"""
total = counts["chat_tokens"].sum()
context_window = 1_050_000          # GPT-6 Luna, checked on 24 Dec 2026
price = 0.10                        # dollars per million input tokens, the same day

print(f"the whole archive: {total / 1e6:.1f} million chat tokens")
print(f"that is {total / context_window:.0f} times what the model can read at once")
print(f"and even if it fitted, one question would cost ${eda.archive_cost(rows, price):.2f}")
""")
md(r"""
## 4. From an article to chunks, step by step

First on a tiny invented article and with a limit of 40 tokens instead of 512, so that everything fits on the screen.
""")
code(r'''
small_article = {
    "article_id": "demo",
    "url": "https://example.com/demo/",
    "title": "Bridge closed for repairs",
    "published": "2026-03-01T10:00:00",
    "text": """The city closed the old bridge on Monday. Buses take another road.

The repairs will last two months. They cost 40 million drams.

## What drivers should know

Parking near the river is free until May. The police will help at the crossing. A map is on the city's site.""",
}
''')
md("**Step 1.** Split at the headings, the lines that start with `##`.")
code(r"""
sections = chunking.split_sections(small_article["text"])

for heading, paragraphs in sections:
    print("heading:", heading)
    for paragraph in paragraphs:
        print("   paragraph:", paragraph)
""")
md(r"""
**Step 2.** Every chunk starts with a header: the word `passage:`, the headline, and the section heading. Without it, a
chunk that says "They cost 40 million drams" could be about anything. The header takes up room, so we subtract it.
""")
code(r"""
small_limit = 40

for heading, paragraphs in sections:
    header = chunking.make_header(small_article["title"], heading)
    header_tokens = tokens.embedder_tokens(header)
    print(repr(header))
    print(f"   {header_tokens} tokens, so {small_limit} - {header_tokens} = {small_limit - header_tokens} are left for the text")
""")
md("**Step 3.** Fill a chunk with whole paragraphs until the next one does not fit. This is the heart of it:")
code("show(chunking.pack_paragraphs)")
md("The same loop on our small article, with every decision printed:")
code(r"""
heading, paragraphs = sections[0]
budget = small_limit - tokens.embedder_tokens(chunking.make_header(small_article["title"], heading))
current = []

print(f"room for the text: {budget} tokens")
for paragraph in paragraphs:
    alone = tokens.embedder_tokens(paragraph)
    together = tokens.embedder_tokens("\n\n".join(current + [paragraph]))
    print(f"\nnext paragraph: {alone} tokens: {paragraph}")
    if together <= budget:
        current.append(paragraph)
        print(f"   together with this chunk {together} <= {budget}: it goes in")
    else:
        print(f"   together with this chunk {together} > {budget}: close the chunk, start a new one")
        current = chunking.start_with_overlap(current, paragraph, budget)
        print(f"   the new chunk starts with: {current[0]}")
""")
md("**Step 4.** The new chunk repeats the last sentence of the one before, so a thought cut in two can be found from both sides.")
code("show(chunking.start_with_overlap)")
md("**Step 5.** A paragraph that is too long for any chunk is cut between its sentences. Our last paragraph is one:")
code(r"""
show(chunking.cut_long_paragraph)

heading, paragraphs = sections[1]
budget = small_limit - tokens.embedder_tokens(chunking.make_header(small_article["title"], heading))
print(f"room: {budget} tokens, the paragraph has {tokens.embedder_tokens(paragraphs[0])}")
for piece in chunking.cut_long_paragraph(paragraphs[0], budget):
    print(f"   {tokens.embedder_tokens(piece)} tokens: {piece}")
""")
md("All steps together:")
code(r"""
show(chunking.chunk_article)

for number, chunk in enumerate(chunking.chunk_article(small_article, max_tokens=small_limit), start=1):
    print(f"--- chunk {number}, {chunk['tokens']} tokens")
    print(chunk["text"])
    print()
""")
md(r"""
Find the repeated sentence, and the paragraph that was cut between two sentences because it was too long for one chunk.

## 5. A real long article

The same code with the real limit of 512. For each chunk we print its section heading and how its text starts.
""")
code(r"""
wanted = "10008843"           # an analysis with section headings
long_article = next(article for article in articles if article["article_id"] == wanted)
its_chunks = chunking.chunk_article(long_article)

print(long_article["title"])
print(long_article["url"])
print(tokens.embedder_tokens(long_article["text"]), "tokens in the article")
print()
for number, chunk in enumerate(its_chunks, start=1):
    header, body = chunk["text"].split("\n\n", 1)
    heading = header.split("\n")[1] if "\n" in header else "(no heading)"
    print(f"chunk {number}: {chunk['tokens']:3} tokens | {heading[:60]}")
    print(f"         starts with: {body[:80]}...")
""")
code(r"""
# are these the chunks that were embedded?
saved = [chunk["text"] for chunk in chunks if chunk["article_id"] == wanted]
print([chunk["text"] for chunk in its_chunks] == saved)
""")
md(r"""
## 6. Was all this work worth it?

The simple way is to cut every 512 tokens, wherever that falls. We cut 300 long articles both ways and ask: how many
chunks end in the middle of a sentence?
""")
code(r"""
# ~15 s
long_ones = [article for article in articles if len(article["text"]) > 4000][:300]


def cut_every_512(text):
    encoded = tokens.embedder_tokenizer().encode(text, add_special_tokens=False)
    pieces = []
    for start in range(0, len(encoded.ids), 512):
        part = encoded.offsets[start:start + 512]
        pieces.append(text[part[0][0]:part[-1][1]])
    return pieces


def ends_mid_sentence(text):
    return text.rstrip()[-1] not in "։.!?»…:՝"


ours = [chunk["text"] for article in long_ones for chunk in chunking.chunk_article(article)]
simple = [piece for article in long_ones for piece in cut_every_512(article["text"])]

for name, pieces in (("every 512 tokens", simple), ("our chunking", ours)):
    broken = sum(ends_mid_sentence(piece) for piece in pieces)
    print(f"{name:17} {len(pieces):5} chunks, {broken / len(pieces):.0%} end in the middle of a sentence")
""")
md(r"""
Cutting blindly breaks a sentence at the end of about 3 chunks in 4 (24 Dec). Ours still shows some: mostly lists and
lines that have no full stop at all, so there is no sentence end to find.

## 7. All chunks in numbers
""")
code(r"""
chunk_tokens = [chunk["tokens"] for chunk in chunks]
print(eda.describe(chunk_tokens))
print("longer than the limit:", sum(count > config.MAX_CHUNK_TOKENS for count in chunk_tokens))
""")
code(r"""
starts = list(range(0, 512, 64))
labels = [f"{start + 1}-{start + 64}" for start in starts]
per_bin = pd.cut(pd.Series(chunk_tokens), bins=starts + [512], labels=labels).value_counts().reindex(labels)

axis = bar_chart(labels, list(per_bin), "Chunks by length", "tokens in the chunk")
axis.set_ylabel("chunks")
plt.show()
""")
code(r"""
per_article = eda.chunks_per_article(chunks)
shown = {str(number): per_article.get(number, 0) for number in range(1, 6)}
shown["6 or more"] = sum(count for number, count in per_article.items() if number >= 6)

bar_chart(list(shown), list(shown.values()), "Most articles are one chunk", "chunks in the article")
plt.show()
""")
md(r"""
### What if the chunks were smaller?

Smaller chunks point more precisely at the answer, but each one knows less about its surroundings, and there are more to
store. We cut the same 1,000 articles with three limits.
""")
code(r"""
# ~10 s
sample = articles[::20][:1000]
comparison = []
for max_tokens in (128, 256, 512):
    made = []
    for article in sample:
        made.extend(chunking.chunk_article(article, max_tokens))
    header_share = sum(tokens.embedder_tokens(chunking.make_header(chunk["title"], None)) for chunk in made[:500])
    header_share /= sum(chunk["tokens"] for chunk in made[:500])
    comparison.append({
        "limit": max_tokens,
        "chunks": len(made),
        "median tokens": eda.describe([chunk["tokens"] for chunk in made])["median"],
        "share of the header": f"{header_share:.0%}",
    })

pd.DataFrame(comparison)
""")
md(r"""
The header is repeated in every chunk, so with small chunks a large part of what we store is the same headline again.

## Next

The chunks are ready, and each one already has its vector. In the second notebook they go into Weaviate, and we start
searching.
""")


if __name__ == "__main__":
    build("1_articles_and_chunks")
