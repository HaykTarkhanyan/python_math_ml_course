"""Step 5. Three ways to search the same collection: by words, by meaning, and both together.

Every function returns "hits", best first. One hit:
    {"chunk": 812, "article_id": "10041827", "title": "...", "published": "2026-03-01T...", "url": "...",
     "text": "...", "score": 0.71}
Scores of different searches cannot be compared: BM25 has no upper limit, cosine similarity is at most 1.
"""
from datetime import datetime, timedelta, timezone

from weaviate.classes.query import Filter, HybridFusion, MetadataQuery

from news_search.store import word_starts


def keyword_search(collection, question, limit=50, field="starts", filters=None):
    """BM25: count the question's words in every chunk; rare words count more.
    field="text" compares whole words, field="starts" their first 5 letters."""
    query = word_starts(question) if field == "starts" else question
    reply = collection.query.bm25(
        query=query,
        query_properties=[field],
        limit=limit,
        filters=filters,
        return_metadata=MetadataQuery(score=True),
    )
    return to_hits(reply)


def vector_search(collection, question_vector, limit=50, filters=None):
    """The chunks whose vectors are nearest to the question's vector. The score is the cosine similarity."""
    reply = collection.query.near_vector(
        near_vector=question_vector.tolist(),
        limit=limit,
        filters=filters,
        return_metadata=MetadataQuery(distance=True),
    )
    return to_hits(reply)


def hybrid_search(collection, question, question_vector, limit=50, alpha=0.5, fusion=HybridFusion.RANKED, filters=None):
    """Both searches in one call, and Weaviate merges the two lists.
    alpha: 0 is keywords only, 1 is vectors only.
    fusion: RANKED adds up 1/(60 + rank), RELATIVE_SCORE rescales both scores to 0..1 and adds them."""
    reply = collection.query.hybrid(
        query=word_starts(question),
        query_properties=["starts"],
        vector=question_vector.tolist(),
        alpha=alpha,
        fusion_type=fusion,
        limit=limit,
        filters=filters,
        return_metadata=MetadataQuery(score=True),
    )
    return to_hits(reply)


def date_filter(date_from=None, date_to=None):
    """Two days as "2026-06-01", both included. The filter runs before the search, so we still get `limit` hits."""
    conditions = []
    if date_from:
        first_moment = datetime.fromisoformat(date_from).replace(tzinfo=timezone.utc)
        conditions.append(Filter.by_property("published").greater_or_equal(first_moment))
    if date_to:
        next_day = datetime.fromisoformat(date_to).replace(tzinfo=timezone.utc) + timedelta(days=1)
        conditions.append(Filter.by_property("published").less_than(next_day))
    return Filter.all_of(conditions) if conditions else None


def to_hits(reply):
    """Weaviate's reply as plain dictionaries."""
    hits = []
    for item in reply.objects:
        if item.metadata.distance is not None:
            score = 1 - item.metadata.distance      # Weaviate returns the cosine distance
        else:
            score = item.metadata.score
        hits.append({
            "chunk": item.properties["number"],
            "article_id": item.properties["article_id"],
            "title": item.properties["title"],
            "published": item.properties["published"].isoformat(),
            "url": item.properties["url"],
            "text": item.properties["text"],
            "score": score,
        })
    return hits
