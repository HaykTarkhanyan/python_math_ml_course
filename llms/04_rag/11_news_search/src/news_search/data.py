"""Step 1. Read the files in data/: the articles, their chunks, the vectors and the test questions."""
import gzip
import json
from urllib.parse import unquote

import numpy as np

from news_search import config


def read_jsonl(path):
    """One JSON object per line, compressed."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def load_articles():
    """The full articles: article_id, url, title, published, text."""
    return read_jsonl(config.ARTICLES_PATH)


def load_chunks():
    """The pieces we search in: article_id, url, title, published, text, tokens."""
    return read_jsonl(config.CHUNKS_PATH)


def load_vectors():
    """One ATE-2 vector per chunk, in the same order as the chunks."""
    return np.load(config.VECTORS_PATH).astype(np.float32)


def load_questions(group=None):
    """Questions with the articles that answer them. group: "staff" (46 real ones), "curated" (20), or None for all."""
    questions = json.loads(config.QUESTIONS_PATH.read_text(encoding="utf-8"))
    return [question for question in questions if group is None or question["set"] == group]


def article_id(url):
    """https://infocom.am/10041827/  ->  10041827"""
    last_part = unquote(url).rstrip("/").split("/")[-1]
    return last_part.lower()
