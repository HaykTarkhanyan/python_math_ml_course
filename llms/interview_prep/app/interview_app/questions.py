"""The question bank: questions.json, and how an interview is put together from it."""
import json
import random
from pathlib import Path

QUESTIONS = {q["id"]: q for q in json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))}
TOPICS = list(dict.fromkeys(q["topic"] for q in QUESTIONS.values()))         # in the order of the file


def choose(topic, how_many):
    """Different questions, in random order. The topic "all" takes them from everywhere."""
    ids = [q["id"] for q in QUESTIONS.values() if topic in ("all", q["topic"])]
    return random.sample(ids, min(how_many, len(ids)))
