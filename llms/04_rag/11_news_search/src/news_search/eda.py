"""Look at the data before building anything: how long are the articles, how many tokens, how many chunks, from when?"""
from collections import Counter

from news_search import config
from news_search.tokens import chat_tokenizer, embedder_tokenizer


def count_articles(articles, batch_size=500):
    """One row of numbers per article. About 20 s for all 20,546."""
    rows = []
    for start in range(0, len(articles), batch_size):
        batch = articles[start:start + batch_size]
        texts = [f"{article['title']}\n\n{article['text']}" for article in batch]
        for article, text, encoded, chat in zip(
            batch,
            texts,
            embedder_tokenizer().encode_batch(texts),
            chat_tokenizer().encode_batch(texts, num_threads=2),
        ):
            rows.append({
                "article_id": article["article_id"],
                "month": article["published"][:7],
                "characters": len(text),
                "words": len(text.split()),
                "embedder_tokens": len(encoded.ids),
                "chat_tokens": len(chat),
            })
    return rows


def describe(numbers):
    """The five numbers worth knowing about a list of lengths."""
    ordered = sorted(numbers)
    return {
        "smallest": ordered[0],
        "median": ordered[len(ordered) // 2],
        "mean": round(sum(ordered) / len(ordered)),
        "90% are below": ordered[int(len(ordered) * 0.9)],
        "largest": ordered[-1],
    }


def share_too_long(rows, limit=None):
    """The share of articles that would lose their end if we embedded them without cutting."""
    limit = limit or config.MAX_CHUNK_TOKENS
    return sum(row["embedder_tokens"] > limit for row in rows) / len(rows)


def articles_per_month(rows):
    return dict(sorted(Counter(row["month"] for row in rows).items()))


def chunks_per_article(chunks):
    """{1: 17532, 2: 2068, ...}: how many articles became 1 chunk, 2 chunks, ..."""
    per_article = Counter(chunk["article_id"] for chunk in chunks)
    return dict(sorted(Counter(per_article.values()).items()))


def archive_cost(rows, dollars_per_million):
    """What one question would cost if we pasted the whole archive into the prompt instead of searching."""
    return sum(row["chat_tokens"] for row in rows) / 1e6 * dollars_per_million
