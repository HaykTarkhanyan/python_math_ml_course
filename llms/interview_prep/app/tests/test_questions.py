"""The question bank: what every question needs, and how an interview is put together."""
import re
from pathlib import Path

from interview_app import main
from interview_app.questions import QUESTIONS, TOPICS, choose


def test_every_question_is_complete():
    assert len(QUESTIONS) == 23
    for q in QUESTIONS.values():
        assert set(q) == {"id", "topic", "question", "points", "lessons"}, q["id"]
        assert q["question"]["en"].endswith(("?", ".")) and q["question"]["hy"].endswith("։"), q["id"]
        assert 3 <= len(q["points"]["en"]) == len(q["points"]["hy"]) <= 5, q["id"]
        # a lecture, or the slides of a lesson that has no recording yet
        address = r"https://(youtu\.be/[\w-]{11}|github\.com/HaykTarkhanyan/python_math_ml_course/blob/main/[\w/]+\.pdf)"
        assert q["lessons"] and all(re.fullmatch(address, lesson["url"]) for lesson in q["lessons"]), q["id"]


def test_an_interview_never_repeats_a_question():
    for topic in ("all", *TOPICS):
        for _ in range(20):
            ids = choose(topic, 3)
            assert len(ids) == len(set(ids)) >= 2
            assert topic == "all" or {QUESTIONS[i]["topic"] for i in ids} == {topic}


def test_the_page_has_words_for_every_topic_and_every_problem():
    texts = (Path(main.__file__).parent / "page" / "texts.js").read_text(encoding="utf-8")
    code = "".join(file.read_text(encoding="utf-8") for file in Path(main.__file__).parent.glob("*.py"))
    codes = set(re.findall(r'Refused\(\d+, "(\w+)"', code)) - {"not_found"}        # the page never asks for what is not there
    assert len(codes) >= 9
    for word in ("all", *TOPICS, "no_connection", "no_microphone", *codes):
        assert texts.count(f"\n    {word}: ") == 2, word                     # once in Armenian, once in English
