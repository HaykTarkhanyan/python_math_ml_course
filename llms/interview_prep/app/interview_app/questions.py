"""The question bank: questions.json, and how an interview is put together from it.

One question holds:  difficulty  1: you can answer it after the lecture, 2: you have to connect ideas, 3: it takes experience or several steps
                     question    the text, in Armenian and English
                     points      what a good answer contains, 3 to 5 points in both languages
                     lessons     where the course taught it
The questions that belong to one job (jobs.py) have the same form and the topic "job".
"""
import json
import random
from collections import Counter
from pathlib import Path

BANK = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
QUESTIONS = {question["id"]: question for question in BANK}
TOPICS = list(dict.fromkeys(question["topic"] for question in BANK))         # each once, in the order of the file
NEVER_ASKED = 0.3                           # a new question comes after one that went really badly and before one that went well


def choose(questions, how_many, shares):
    """Different questions. The topics take turns, and in each topic the ones this person needs most come first.

    `shares`: question id -> the part of its points that was there the last time, 0 to 1. A bit of luck keeps two interviews different.
    """
    waiting = sorted(questions, key=lambda question: shares.get(question["id"], NEVER_ASKED) + random.random() / 2)
    chosen = []
    while waiting and len(chosen) < how_many:
        used = Counter(question["topic"] for question in chosen)
        following = min(waiting, key=lambda question: used[question["topic"]])         # of several, min takes the first
        chosen.append(following)
        waiting.remove(following)
    return chosen
