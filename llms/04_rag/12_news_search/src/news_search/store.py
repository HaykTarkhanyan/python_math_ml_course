"""Step 4. Put the chunks into Weaviate, our vector database.

Weaviate keeps the text, the vector and the date of a chunk together, and builds an index for each kind of search:
    the vectors          for search by meaning
    text and starts      for keyword search (BM25)
    published            for date filters
"""
import logging
import os
import re
import time
from datetime import datetime, timezone

import weaviate
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.classes.query import Filter

from news_search import config

log = logging.getLogger(__name__)
COLLECTION = "Chunk"


def start_weaviate():
    """Start Weaviate inside our Python process: no server, no account. Works on Linux and macOS (Colab is Linux).
    On Windows it has to run in WSL or Docker: set NEWS_SEARCH_WEAVIATE=local to connect to that one instead."""
    if os.environ.get("NEWS_SEARCH_WEAVIATE") == "local":
        return weaviate.connect_to_local(port=8079, grpc_port=50050)
    return weaviate.connect_to_embedded(
        persistence_data_path=str(config.WEAVIATE_DIR),
        environment_variables={
            "LOG_LEVEL": "error",
            "CLUSTER_ADVERTISE_ADDR": "127.0.0.1",   # some cloud machines have no private address to announce
        },
    )


def create_collection(client):
    """A collection is like a table. We bring our own vectors, so Weaviate does not call any embedding model."""
    client.collections.delete(COLLECTION)
    return client.collections.create(
        COLLECTION,
        vector_config=Configure.Vectors.self_provided(),
        properties=[
            Property(name="number", data_type=DataType.INT),
            Property(name="article_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="url", data_type=DataType.TEXT, index_searchable=False),
            Property(name="published", data_type=DataType.DATE),
            Property(name="title", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
            Property(name="text", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
            Property(name="starts", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
        ],
    )


def word_starts(text):
    """The first 5 letters of every word, a crude cure for Armenian endings.

    "Կառավարության որոշումը"  ->  "կառավ որոշո"      and "կառավարությունը" also becomes "կառավ"
    """
    words = re.findall(r"\w+", text.lower().replace("և", "եւ"))
    return " ".join(word[:5] for word in words)


def chunk_to_object(number, chunk):
    """One chunk as Weaviate stores it."""
    text = chunk["text"].removeprefix("passage: ")
    return {
        "number": number,
        "article_id": chunk["article_id"],
        "url": chunk["url"],
        "published": datetime.fromisoformat(chunk["published"]).replace(tzinfo=timezone.utc),
        "title": chunk["title"],
        "text": text,
        "starts": word_starts(text),
    }


def fill_collection(collection, chunks, vectors):
    """Send all chunks in batches of 200, then check that none was lost. Returns the seconds it took."""
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    started = time.time()

    # 1. send
    with collection.batch.fixed_size(batch_size=200) as batch:
        for number, (chunk, vector) in enumerate(zip(chunks, vectors)):
            batch.add_object(properties=chunk_to_object(number, chunk), vector=vector.tolist())
            if number and number % 5000 == 0:
                elapsed = time.time() - started
                left = elapsed / number * (len(chunks) - number)
                log.info(f"{number}/{len(chunks)} chunks, {elapsed:.0f} s elapsed, about {left:.0f} s left")

    # 2. check: a failed object raises no error by itself
    failed = collection.batch.failed_objects
    if failed:
        raise RuntimeError(f"{len(failed)} chunks failed, the first one: {failed[0].message}")
    stored = collection.aggregate.over_all(total_count=True).total_count
    if stored != len(chunks):
        raise RuntimeError(f"sent {len(chunks)} chunks, Weaviate has {stored}")
    return time.time() - started


def read_article(collection, article_id):
    """The full text of one article: its chunks, put back in order."""
    reply = collection.query.fetch_objects(
        filters=Filter.by_property("article_id").equal(str(article_id)),
        limit=100,
    )
    if not reply.objects:
        raise KeyError(f"no article with the id {article_id}")
    parts = sorted(reply.objects, key=lambda item: item.properties["number"])
    return "\n".join(item.properties["text"] for item in parts)
