"""All the search steps behind one door: find(question, method). The command line and the agent use this."""
import logging
import time

from news_search import config, data, embedding, reranking, search, store

log = logging.getLogger(__name__)


class NewsSearch:
    """Keeps the open collection and the loaded models, so a question only pays for its own search."""

    def __init__(self, collection, embedder, reranker=None):
        self.collection = collection
        self.embedder = embedder
        self.reranker = reranker

    def find(self, question, method="vector", limit=10, date_from=None, date_to=None):
        """method: "keyword", "vector", "hybrid", or "rerank" (vector search, then the reranker on its best 50)."""
        filters = search.date_filter(date_from, date_to)
        if method == "keyword":
            return search.keyword_search(self.collection, question, limit, filters=filters)

        question_vector = embedding.embed_questions(self.embedder, [question])[0]
        if method == "vector":
            return search.vector_search(self.collection, question_vector, limit, filters=filters)
        if method == "hybrid":
            return search.hybrid_search(self.collection, question, question_vector, limit, filters=filters)
        if method == "rerank":
            if self.reranker is None:
                raise ValueError("the reranker is not loaded")
            candidates = search.vector_search(self.collection, question_vector, config.RERANK_POOL, filters=filters)
            return reranking.rerank(self.reranker, question, candidates)[:limit]
        raise ValueError(f"unknown method: {method}")

    def read(self, article_id):
        return store.read_article(self.collection, article_id)


def open_search(client, with_reranker=False):
    """Fill Weaviate on the first run, reuse it after that, and load the models."""
    if client.collections.exists(store.COLLECTION):
        collection = client.collections.get(store.COLLECTION)
    else:
        collection = store.create_collection(client)
        seconds = store.fill_collection(collection, data.load_chunks(), data.load_vectors())
        log.info(f"chunks loaded into Weaviate in {seconds:.0f} s")

    started = time.time()
    embedder = embedding.load_embedder()
    reranker = reranking.load_reranker() if with_reranker else None
    log.info(f"models ready in {time.time() - started:.0f} s on {embedding.pick_device()}")
    return NewsSearch(collection, embedder, reranker)
