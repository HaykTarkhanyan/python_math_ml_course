"""Step 6. A slower, more careful second look: the reranker reads the question and a chunk together.

ATE-2 embeds a chunk before it knows the question. The reranker sees both at once, so it can judge better, but it needs
one run of the model for every pair. That is why it only reads the 50 best chunks of a search.
"""
from sentence_transformers import CrossEncoder

from news_search import config
from news_search.embedding import number_type, pick_device


def load_reranker():
    """A 2.3 GB download the first time. Too slow without a GPU."""
    return CrossEncoder(
        config.RERANKER,
        device=pick_device(),
        max_length=1024,
        model_kwargs={"torch_dtype": number_type()},
    )


def rerank(reranker, question, hits):
    """The same hits in a new order. The score of the first search stays in "search_score"."""
    pairs = [(question, hit["text"]) for hit in hits]
    scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)

    rescored = []
    for hit, score in zip(hits, scores):
        rescored.append({**hit, "search_score": hit["score"], "score": float(score)})
    return sorted(rescored, key=lambda hit: hit["score"], reverse=True)
