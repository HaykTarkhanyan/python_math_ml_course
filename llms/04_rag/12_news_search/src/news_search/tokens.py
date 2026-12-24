"""Two ways to count tokens. Each model cuts text in its own way, so each limit needs its own count.

    embedder_tokens   ATE-2's tokens:          a chunk must fit into 512 of them
    chat_tokens       the chat model's tokens: we pay for these in every prompt
"""
from functools import lru_cache

import tiktoken
from tokenizers import Tokenizer

from news_search import config


@lru_cache(maxsize=1)
def embedder_tokenizer():
    """ATE-2's own tokenizer, a 17 MB download the first time. The model itself is not needed for counting."""
    return Tokenizer.from_pretrained(config.EMBEDDER)


@lru_cache(maxsize=1)
def chat_tokenizer():
    """OpenAI's public tokenizer. Close to what the chat model uses, good enough for a budget."""
    return tiktoken.get_encoding("o200k_base")


def embedder_tokens(text):
    """Counts the two special tokens at the start and the end too, because they take up room."""
    return len(embedder_tokenizer().encode(text).ids)


def chat_tokens(text):
    return len(chat_tokenizer().encode(text))
