"""The question bank: what every question needs, and how an interview is put together."""
import re
from pathlib import Path

from interview_app import main
from interview_app.questions import QUESTIONS, TOPICS, choose


def test_every_question_is_complete():
    assert len(QUESTIONS) == 20
    for q in QUESTIONS.values():
        assert set(q) == {"id", "topic", "question", "points", "lessons"}, q["id"]
        assert q["question"]["en"].endswith(("?", ".")) and q["question"]["hy"].endswith("։"), q["id"]
        assert 3 <= len(q["points"]["en"]) == len(q["points"]["hy"]) <= 5, q["id"]
        assert q["lessons"] and all(re.fullmatch(r"https://youtu\.be/[\w-]{11}", lesson["url"]) for lesson in q["lessons"]), q["id"]


def test_an_interview_never_repeats_a_question():
    for topic in ("all", *TOPICS):
        for _ in range(20):
            ids = choose(topic, 3)
            assert len(ids) == len(set(ids)) >= 2
            assert topic == "all" or {QUESTIONS[i]["topic"] for i in ids} == {topic}


def test_the_page_has_words_for_every_topic_and_every_problem():
    texts = (Path(main.__file__).parent / "page" / "texts.js").read_text(encoding="utf-8")
    errors = (Path(main.__file__).parent / "errors.py").read_text(encoding="utf-8")
    limits = (Path(main.__file__).parent / "limits.py").read_text(encoding="utf-8")
    codes = re.findall(r'Refused\(\d+, "(\w+)"', errors + limits)
    assert len(codes) >= 7
    for word in ("all", *TOPICS, "bad_request", "no_connection", *codes):
        assert texts.count(f"\n    {word}: ") == 2, word                     # once in Armenian, once in English
