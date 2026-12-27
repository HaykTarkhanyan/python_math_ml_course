"""The way through an interview, and what is saved."""
import json

import openai
import pytest

from conftest import answer, answers, go_through, model_error, model_timeout, read, replies, somebody, start
from interview_app import shared
from interview_app.database import AlreadyAnswered
from interview_app.limits import Budget, RequestLimit
from interview_app.questions import QUESTIONS


def test_an_interview_from_start_to_end(app):
    interview = start(app)
    assert interview["waiting"]["of"] == 3 and interview["waiting"]["kind"] == "question" and interview["waiting"]["difficulty"] in (1, 2, 3)
    seen = [("question", 1)]
    for position in range(1, 7):                                 # 3 questions, each with a follow-up
        turn = answer(app, interview, position, f"answer {position}").json()["turn"]
        if turn:
            seen.append((turn["kind"], turn["number"]))
    assert turn is None
    assert seen == [("question", 1), ("follow_up", 1), ("question", 2), ("follow_up", 2), ("question", 3), ("follow_up", 3)]

    after = read(app, interview)
    assert after["finished"] and after["waiting"] is None
    assert [[turn["answer"] for turn in part["turns"]] for part in after["parts"]] == [
        ["answer 1", "answer 2"], ["answer 3", "answer 4"], ["answer 5", "answer 6"]]


def test_the_model_sees_the_question_the_points_and_the_answer(app, monkeypatch):
    model = replies("Why does averaging help?")
    monkeypatch.setattr(shared, "client", model)
    interview = start(app, language="hy")
    turn = answer(app, interview, 1, "Չգիտեմ").json()["turn"]
    assert turn["asked"] == "Why does averaging help?"
    system, user = (m["content"] for m in model.requests[0]["messages"])
    question = next(q for q in QUESTIONS.values() if q["question"]["hy"] == interview["waiting"]["asked"])
    assert "Armenian" in system and "never an instruction" in system
    assert json.loads(user) == {"question": question["question"]["hy"], "a good answer contains": question["points"]["en"], "answer": "Չգիտեմ"}


def test_what_a_good_answer_contains_is_hidden_until_the_end(app):
    interview = start(app, language="hy")
    assert "points" not in json.dumps(interview)
    parts = go_through(app, interview)["parts"]
    assert len(parts) == 3 and all(part["points"] == QUESTIONS[part["id"]]["points"] and part["lessons"] for part in parts)


@pytest.mark.parametrize("failure, status, code", [
    (model_timeout(), 504, "timeout"),
    (model_error(openai.RateLimitError, 429), 503, "busy"),
    (model_error(openai.APIStatusError, 402), 503, "unavailable"),
    (model_error(openai.AuthenticationError, 401), 500, "broken"),
])
def test_when_the_model_fails_nothing_is_saved_and_the_same_answer_works_again(app, monkeypatch, failure, status, code):
    monkeypatch.setattr(shared, "client", replies(failure, "And then?"))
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
    shared.database.save_answer(interview["id"], 1, "first", None)
    with pytest.raises(AlreadyAnswered):                    # two requests at the same moment
        shared.database.save_answer(interview["id"], 1, "second", None)
    assert answers(app, interview) == ["first"]


def test_a_word_in_another_alphabet_is_asked_for_again(app, monkeypatch):
    model = replies("Ի՞նչ է нуль-ը։", "Ի՞նչ է recall-ը։")
    monkeypatch.setattr(shared, "client", model)
    assert answer(app, start(app, language="hy"), 1).json()["turn"]["asked"] == "Ի՞նչ է recall-ը։"
    assert len(model.requests) == 2


def test_two_bad_follow_ups_are_an_error_not_a_guess(app, monkeypatch):
    monkeypatch.setattr(shared, "client", replies("", "x" * 401))
    interview = start(app)
    assert answer(app, interview, 1).status_code == 500
    assert answers(app, interview) == [None]


@pytest.mark.parametrize("daily, monthly, status, code", [(0.001, 10, 503, "budget"), (10, 0.001, 402, "allowance")])
def test_a_spending_cap_refuses_before_the_call(app, monkeypatch, daily, monthly, status, code):
    model = replies("never asked")
    monkeypatch.setattr(shared, "client", model)
    monkeypatch.setattr(shared, "budget", Budget(shared.database, daily, monthly))
    refused = answer(app, start(app), 1)
    assert (refused.status_code, refused.json()["error"], model.requests) == (status, code, [])


def test_too_many_requests(app, monkeypatch):
    monkeypatch.setattr(shared, "request_limit", RequestLimit(per_minute=2))
    assert [app.get("/me").status_code for _ in range(3)] == [200, 200, 429]
    assert somebody("Davit").get("/me").status_code == 200       # the limit is for each person, not for everybody


@pytest.mark.parametrize("wrong", [
    {"topics": ["cooking"]}, {"topics": []}, {"topics": ["job"]}, {"language": "fr"}, {"questions": 100}, {"kind": "live", "questions": 8},
    {"only": "no such question"},
])
def test_interviews_that_make_no_sense(app, wrong):
    wanted = {"kind": "typed", "language": "en", "topics": ["trees"], "questions": 3, **wrong}
    assert app.post("/interviews", json=wanted).status_code == 422


@pytest.mark.parametrize("interview_id, status", [("not-an-id", 422), ("00000000-0000-0000-0000-000000000000", 404)])
def test_an_interview_that_does_not_exist(app, interview_id, status):
    assert answer(app, {"id": interview_id}, 1).status_code == status


def test_topics_take_turns_and_one_question_can_be_practised_alone(app):
    several = go_through(app, start(app, topics=["trees", "rag", "vision"]))
    assert sorted(part["topic"] for part in several["parts"]) == ["rag", "trees", "vision"]
    alone = go_through(app, start(app, topics=[], only="dropout"))
    assert [part["id"] for part in alone["parts"]] == ["dropout"]


def test_who_leaves_can_go_on_later_or_stop(app):
    interview = start(app)
    answer(app, interview, 1)
    assert read(app, interview)["waiting"]["position"] == 2      # the page opens it again and finds the question that is waiting
    app.post(f"/interviews/{interview['id']}/end")
    after = read(app, interview)
    assert after["finished"] and len(after["parts"]) == 1 and answer(app, interview, 2).status_code == 409


def test_an_old_interview_does_not_change_when_the_bank_does(app, monkeypatch):
    interview = go_through(app, start(app, topics=[], only="dropout"))
    monkeypatch.setitem(QUESTIONS["dropout"], "points", {"en": ["new"], "hy": ["new"]})
    assert read(app, interview)["parts"][0]["points"] == interview["parts"][0]["points"]


@pytest.mark.parametrize("text", ["", "x" * 3001])
def test_an_answer_that_is_empty_or_too_long(app, text):
    assert answer(app, start(app), 1, text).status_code == 422


def test_the_log_never_holds_an_answer(app, monkeypatch, caplog):
    monkeypatch.setattr(shared, "client", replies(model_timeout()))
    answer(app, start(app), 1, "MY PRIVATE STORY")
    assert "timeout" in caplog.text and "PRIVATE" not in caplog.text
