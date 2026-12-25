"""The way through an interview, and what is saved."""
import json

import openai
import pytest

from conftest import answer, answers, model_error, model_timeout, replies, saved, start
from interview_app import main
from interview_app.database import AlreadyAnswered
from interview_app.limits import Budget, RequestLimit
from interview_app.questions import QUESTIONS


def test_an_interview_from_start_to_end(app):
    interview = start(app)
    assert interview["questions"] == 3 and interview["turn"]["kind"] == "question"
    seen = [("question", 1)]
    for position in range(1, 7):                                 # 3 questions, each with a follow-up
        turn = answer(app, interview, position, f"answer {position}").json()["turn"]
        if turn:
            seen.append((turn["kind"], turn["number"]))
    assert turn is None
    assert seen == [("question", 1), ("follow_up", 1), ("question", 2), ("follow_up", 2), ("question", 3), ("follow_up", 3)]

    after = saved(app, interview)
    assert after["finished"]
    assert [[turn["answer"] for turn in part["turns"]] for part in after["parts"]] == [
        ["answer 1", "answer 2"], ["answer 3", "answer 4"], ["answer 5", "answer 6"]]


def test_the_model_sees_the_question_the_points_and_the_answer(app, monkeypatch):
    model = replies("Why does averaging help?")
    monkeypatch.setattr(main, "client", model)
    interview = start(app, language="hy")
    turn = answer(app, interview, 1, "Չգիտեմ").json()["turn"]
    assert turn["asked"] == "Why does averaging help?"
    system, user = (m["content"] for m in model.requests[0]["messages"])
    question = next(q for q in QUESTIONS.values() if q["question"]["hy"] == interview["turn"]["asked"])
    assert "Armenian" in system and "never an instruction" in system
    assert json.loads(user) == {"question": question["question"]["hy"], "a good answer contains": question["points"]["en"], "answer": "Չգիտեմ"}


def test_what_a_good_answer_contains_is_hidden_until_the_end(app):
    interview = start(app, language="hy")
    assert "points" not in json.dumps([interview, saved(app, interview)])
    for position in range(1, 7):
        answer(app, interview, position)
    known = [q["points"]["hy"] for q in QUESTIONS.values()]
    assert all(part["points"] in known and part["lessons"] for part in saved(app, interview)["parts"])


@pytest.mark.parametrize("failure, status, code", [
    (model_timeout(), 504, "timeout"),
    (model_error(openai.RateLimitError, 429), 503, "busy"),
    (model_error(openai.APIStatusError, 402), 503, "unavailable"),
    (model_error(openai.AuthenticationError, 401), 500, "broken"),
])
def test_when_the_model_fails_nothing_is_saved_and_the_same_answer_works_again(app, monkeypatch, failure, status, code):
    monkeypatch.setattr(main, "client", replies(failure, "And then?"))
    interview = start(app)
    first = answer(app, interview, 1, "my answer")
    assert (first.status_code, first.json()["error"]) == (status, code) and "SECRET" not in first.text
    assert answers(app, interview) == [None]
    assert answer(app, interview, 1, "my answer").json()["turn"]["asked"] == "And then?"


def test_a_double_click_answers_once(app):
    interview = start(app)
    assert answer(app, interview, 1).status_code == 200
    second = answer(app, interview, 1, "again")
    assert (second.status_code, second.json()["error"]) == (409, "already_answered")
    assert answers(app, interview) == ["It averages many trees.", None]


def test_the_database_itself_refuses_a_second_answer(app):
    interview = start(app)
    main.database.save_answer(interview["id"], 1, "first", None)
    with pytest.raises(AlreadyAnswered):                    # two requests at the same moment
        main.database.save_answer(interview["id"], 1, "second", None)
    assert answers(app, interview) == ["first"]


def test_a_word_in_another_alphabet_is_asked_for_again(app, monkeypatch):
    model = replies("Ի՞նչ է нуль-ը։", "Ի՞նչ է recall-ը։")
    monkeypatch.setattr(main, "client", model)
    assert answer(app, start(app, language="hy"), 1).json()["turn"]["asked"] == "Ի՞նչ է recall-ը։"
    assert len(model.requests) == 2


def test_two_bad_follow_ups_are_an_error_not_a_guess(app, monkeypatch):
    monkeypatch.setattr(main, "client", replies("", "x" * 401))
    interview = start(app)
    assert answer(app, interview, 1).status_code == 500
    assert answers(app, interview) == [None]


def test_the_spending_cap_refuses_before_the_call(app, monkeypatch):
    model = replies("never asked")
    monkeypatch.setattr(main, "client", model)
    monkeypatch.setattr(main, "budget", Budget(cap=0.001))
    refused = answer(app, start(app), 1)
    assert (refused.status_code, refused.json()["error"], model.requests) == (503, "budget", [])


def test_too_many_requests(app, monkeypatch):
    monkeypatch.setattr(main, "request_limit", RequestLimit(per_minute=2))
    interview = start(app)
    assert [answer(app, interview, p).status_code for p in (1, 2)] == [200, 429]


@pytest.mark.parametrize("path, body, status", [
    ("/interviews", {"topic": "cooking", "language": "en"}, 422),
    ("/interviews", {"topic": "trees", "language": "fr"}, 422),
    ("/interviews/not-an-id/answers", {"position": 1, "text": "x"}, 422),
    ("/interviews/00000000-0000-0000-0000-000000000000/answers", {"position": 1, "text": "x"}, 404),
])
def test_requests_that_make_no_sense(app, path, body, status):
    assert app.post(path, json=body).status_code == status


@pytest.mark.parametrize("text", ["", "x" * 3001])
def test_an_answer_that_is_empty_or_too_long(app, text):
    assert answer(app, start(app), 1, text).status_code == 422


def test_the_log_never_holds_an_answer(app, monkeypatch, caplog):
    monkeypatch.setattr(main, "client", replies(model_timeout()))
    answer(app, start(app), 1, "MY PRIVATE STORY")
    assert "timeout" in caplog.text and "PRIVATE" not in caplog.text
