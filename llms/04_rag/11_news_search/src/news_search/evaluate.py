"""Is the search any good? Score it on questions whose right articles are known. All scores count articles, not chunks.

    hit@10      1 if at least one right article is in the first 10
    recall@10   the share of the right articles that are in the first 10
    MRR         1 / the place of the first right article: first 1, second 0.5, tenth 0.1
"""


def article_order(hits):
    """Chunks to articles: an article stands where its best chunk stands."""
    return list(dict.fromkeys(hit["article_id"] for hit in hits))


def score_question(found, expected, k=10):
    """found: article ids, best first. expected: the ids a person linked to the question."""
    ranks = [rank for rank, article_id in enumerate(found, start=1) if article_id in expected]
    in_top_k = [rank for rank in ranks if rank <= k]
    return {
        "hit": 1.0 if in_top_k else 0.0,
        "recall": len(in_top_k) / min(k, len(expected)),
        "reciprocal_rank": 1 / ranks[0] if ranks else 0.0,
        "first_rank": ranks[0] if ranks else None,
    }


def score_search(search, questions, k=10):
    """search: a function from a question's text to hits. Returns the averages and every question's own scores."""
    rows = []
    for question in questions:
        found = article_order(search(question["question"]))
        rows.append({"question": question["question"], **score_question(found, set(question["expected"]), k)})
    count = len(rows)
    averages = {
        f"hit@{k}": sum(row["hit"] for row in rows) / count,
        f"recall@{k}": sum(row["recall"] for row in rows) / count,
        "MRR": sum(row["reciprocal_rank"] for row in rows) / count,
    }
    return averages, rows
