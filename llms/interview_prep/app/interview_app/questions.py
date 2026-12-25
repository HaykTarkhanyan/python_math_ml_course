"""The question bank: questions.json, and how an interview is put together from it.

One question holds:  question  the text, in Armenian and English
                     points    what a good answer contains, 3 to 5 points in both languages
                     lessons   where the course taught it
"""
import json
import random
from pathlib import Path

BANK = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
QUESTIONS = {question["id"]: question for question in BANK}
TOPICS = list(dict.fromkeys(question["topic"] for question in BANK))         # each once, in the order of the file


def choose(topic, how_many):
    """Different questions, in random order. The topic "all" takes them from everywhere."""
    ids = [question["id"] for question in BANK if topic in ("all", question["topic"])]
    return random.sample(ids, min(how_many, len(ids)))
