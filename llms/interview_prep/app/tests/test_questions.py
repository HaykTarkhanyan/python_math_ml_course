"""The question bank: what every question needs, and how an interview is put together."""
import re

from interview_app.questions import QUESTIONS, TOPICS, choose


def test_every_question_is_complete():
    assert len(QUESTIONS) == 20
    for q in QUESTIONS.values():
        assert set(q) == {"id", "topic", "en", "hy", "checklist", "source"}, q["id"]
        assert 3 <= len(q["checklist"]) <= 5, q["id"]
        assert q["en"].endswith(("?", ".")) and q["hy"].endswith("։"), q["id"]
        assert re.fullmatch(r"https://youtu\.be/[\w-]{11}", q["source"]["url"]), q["id"]


def test_an_interview_never_repeats_a_question():
    for topic in ("all", *TOPICS):
        for _ in range(20):
            ids = choose(topic, 3)
            assert len(ids) == len(set(ids)) >= 2
            assert topic == "all" or {QUESTIONS[i]["topic"] for i in ids} == {topic}
