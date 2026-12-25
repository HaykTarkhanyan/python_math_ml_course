"""Step 3. ATE-2 turns text into vectors: 1,024 numbers per text, close together when the meaning is close.

The chunks are already embedded (data/vectors.npy), which took a GPU. Here only the questions go through the model.
"""
import torch
from sentence_transformers import SentenceTransformer

from news_search import config


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def number_type():
    """16-bit numbers instead of 32: half the memory, almost the same vectors."""
    return torch.float16 if pick_device() == "cuda" else torch.bfloat16


def load_embedder():
    """A 2.2 GB download the first time, then about 1.1 GB of memory."""
    return SentenceTransformer(config.EMBEDDER, device=pick_device(), model_kwargs={"torch_dtype": number_type()})


def embed_questions(embedder, questions):
    """ATE-2 was trained with "query: " in front of questions and "passage: " in front of documents, so we do the same.
    Leaving the word out raises no error. The chunks already have theirs (see chunking.py)."""
    texts = [f"query: {question}" for question in questions]
    return embedder.encode(texts, normalize_embeddings=True)


def embed_chunks(embedder, chunks):
    """How data/vectors.npy was made. Length 1 for every vector, so a dot product is the cosine similarity."""
    texts = [chunk["text"] for chunk in chunks]
    return embedder.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
