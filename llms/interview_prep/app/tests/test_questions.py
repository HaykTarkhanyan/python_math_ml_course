"""The question bank: what every question needs, and how an interview is put together."""
import re
from pathlib import Path

from interview_app import main
from interview_app.questions import BANK, QUESTIONS, TOPICS, choose


def test_every_question_is_complete():
    assert len(QUESTIONS) == 52
    for q in QUESTIONS.values():
        assert set(q) == {"id", "topic", "difficulty", "question", "points", "lessons"} and q["difficulty"] in (1, 2, 3), q["id"]
        assert q["question"]["en"].endswith(("?", ".")) and q["question"]["hy"].endswith("։"), q["id"]
        assert 3 <= len(q["points"]["en"]) == len(q["points"]["hy"]) <= 5, q["id"]
        # a lecture, or the slides of a lesson that has no recording yet
        address = r"https://(youtu\.be/[\w-]{11}|github\.com/HaykTarkhanyan/python_math_ml_course/blob/main/[\w/]+\.pdf)"
        assert q["lessons"] and all(re.fullmatch(address, lesson["url"]) for lesson in q["lessons"]), q["id"]


def test_an_interview_never_repeats_a_question():
    for topic in TOPICS:
        of_topic = [question for question in BANK if question["topic"] == topic]
        assert len(of_topic) >= 3
        for _ in range(20):
            ids = [question["id"] for question in choose(of_topic, 3, {})]
            assert len(set(ids)) == 3


def test_the_topics_take_turns():
    for _ in range(20):
        assert len({question["topic"] for question in choose(BANK, len(TOPICS), {})}) == len(TOPICS)


def test_most_topics_have_something_easy_and_something_harder():
    levels = {topic: {question["difficulty"] for question in BANK if question["topic"] == topic} for topic in TOPICS}
    assert all(len(found) >= 2 for found in levels.values()), levels


def test_what_went_badly_comes_back_sooner_than_what_went_well():
    trees = [question for question in BANK if question["topic"] == "trees"]
    bad, *good = [question["id"] for question in trees]
    for _ in range(50):
        assert choose(trees, 1, {bad: 0.0, **{name: 1.0 for name in good}})[0]["id"] == bad


PACKAGE = Path(main.__file__).parent
SENTENCES, NAMES, PROBLEMS = re.split("const (?:TOPICS|PROBLEMS) = ", (PACKAGE / "page" / "texts.js").read_text(encoding="utf-8"))


def words(part):
    """The names in one part of texts.js, first for Armenian, then for English."""
    return [set(re.findall(r"\n    (\w+): ", half)) for half in part.split("\n  en: {")]


def test_the_page_has_words_for_every_topic_and_every_problem():
    codes = set(re.findall(r'Refused\(\d+, "(\w+)"', "".join(file.read_text(encoding="utf-8") for file in PACKAGE.glob("*.py"))))
    assert len(codes) >= 14
    for language in (0, 1):
        assert words(NAMES)[language] == {"job", *TOPICS}
        assert words(PROBLEMS)[language] >= {"no_connection", "no_microphone", *codes}


def test_every_sentence_exists_in_both_languages():
    armenian, english = words(SENTENCES)
    code = "".join(file.read_text(encoding="utf-8") for file in (PACKAGE / "page").rglob("*.js"))
    assert armenian == english >= set(re.findall(r'\bt\("(\w+)"', code))
