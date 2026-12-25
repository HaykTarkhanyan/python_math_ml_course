"""Step 7. From the hits of a search to the exact text the chat model reads. One decision per function:

    one_per_article     several chunks of one article: keep the best one
    fit_budget          how many articles, and how many tokens we are ready to pay for
    best_at_the_ends    in what order
    format_article      what the model sees of each article: number, headline, date, link, text
    build_prompt        the rules, the articles, the question
    assemble            all of the above in order
    cited_sources       after the answer: which articles did it cite?
"""
import re

from news_search import config
from news_search.tokens import chat_tokens

RULES = """Answer the question in Armenian, using ONLY the articles below.
Put the number of the article after every fact, like [1].
If two articles disagree, say so and give both dates.
If the articles do not contain the answer, reply exactly: Տրամադրված հոդվածներում պատասխանը չկա։"""


def one_per_article(hits):
    """Keep the best chunk of every article. The hits arrive best first."""
    kept = {}
    for hit in hits:
        kept.setdefault(hit["article_id"], hit)
    return list(kept.values())


def fit_budget(hits, max_articles=None, token_budget=None):
    """Take articles from the top until the next one would not fit."""
    max_articles = max_articles or config.MAX_ARTICLES
    token_budget = token_budget or config.TOKEN_BUDGET
    chosen = []
    used = 0
    for hit in hits[:max_articles]:
        tokens = chat_tokens(hit["text"])
        if used + tokens > token_budget:
            break
        chosen.append(hit)
        used += tokens
    return chosen


def best_at_the_ends(hits):
    """Best first, second best last: models read the two ends of a long prompt most reliably (video 10)."""
    if len(hits) < 3:
        return list(hits)
    return [hits[0], *hits[2:], hits[1]]


def format_article(number, hit):
    """A number to cite, the headline, the date and the link, then the text."""
    body = hit["text"].removeprefix(hit["title"]).strip()
    return f"[{number}] {hit['title']}\nDate: {hit['published'][:10]} | Link: {hit['url']}\n{body}"


def build_prompt(question, articles):
    context = "\n\n".join(format_article(number, hit) for number, hit in enumerate(articles, start=1))
    return f"{RULES}\n\nARTICLES\n{context}\n\nQUESTION\n{question}"


def assemble(question, hits, max_articles=None, token_budget=None):
    """All the steps in order. Returns the prompt and the articles in it: number n in the prompt is articles[n - 1]."""
    articles = one_per_article(hits)
    articles = fit_budget(articles, max_articles, token_budget)
    articles = best_at_the_ends(articles)
    return build_prompt(question, articles), articles


def cited_sources(answer, articles):
    """The articles the answer cites, for the list under it. A number that was not in the prompt is an error."""
    numbers = sorted({int(number) for number in re.findall(r"\[(\d+)\]", answer)})
    unknown = [number for number in numbers if not 1 <= number <= len(articles)]
    if unknown:
        raise ValueError(f"the answer cites {unknown}, but the prompt had only {len(articles)} articles")
    return [{"number": number, "title": articles[number - 1]["title"], "date": articles[number - 1]["published"][:10],
             "url": articles[number - 1]["url"]} for number in numbers]
