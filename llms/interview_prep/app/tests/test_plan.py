"""The plan of the live interview, without sound, network or database: only the rules."""
import pytest

from interview_app import config
from interview_app.plan import Plan
from interview_app.questions import QUESTIONS

TWO = [QUESTIONS["overfitting"], QUESTIONS["rag"]]


def go_through(plan, how_many):
    """The candidate answers, the model asks for the next step, again and again."""
    names = []
    for _ in range(how_many):
        plan.candidate_said()
        names.append(plan.next_step()["step"])
    return names


def test_the_steps_come_in_order():
    plan = Plan(TWO, "hy")
    assert go_through(plan, 5) == ["project", "a question", "a question", "their question", "feedback"]
    assert plan.at_the_end


def test_a_question_comes_in_the_candidates_language_with_its_points():
    plan = Plan(TWO, "hy")
    go_through(plan, 2)
    assert plan.question_id == "overfitting"
    assert plan.step["question"] == QUESTIONS["overfitting"]["question"]["hy"]
    assert plan.step["a good answer contains"] == QUESTIONS["overfitting"]["points"]["en"]


def test_no_step_without_an_answer():
    plan = Plan(TWO, "en")
    assert plan.next_step()["step"] == "not yet"                 # the greeting is not answered
    go_through(plan, 2)
    second = plan.next_step()                                    # two steps at once
    assert second["step"] == "not yet" and second["the step"]["question"] == QUESTIONS["overfitting"]["question"]["en"]


@pytest.mark.parametrize("words, step", [("Why is that?", "not yet"), ("Ինչո՞ւ։", "not yet"), ("Good.", "a question")])
def test_a_new_question_needs_a_new_answer(words, step):
    plan = Plan(TWO, "en")
    go_through(plan, 2)
    plan.candidate_said()
    plan.interviewer_said(words)
    assert plan.next_step()["step"] == step


def test_who_stays_silent_gets_the_next_step():
    plan = Plan(TWO, "en")
    plan.interviewer_said("Are you ready?")
    plan.nobody_answers()
    assert plan.next_step()["step"] == "project"


def test_when_the_time_is_up_only_the_feedback_is_left():
    plan = Plan(TWO, "en")
    go_through(plan, 2)
    plan.skip_to_feedback()
    assert plan.at_the_end and plan.question_id == "overfitting"           # the candidate may be in the middle of an answer
    assert go_through(plan, 2) == ["feedback", "feedback"]


def test_after_a_broken_connection_nothing_is_asked_twice():
    lines = [{"question_id": None}, {"question_id": "overfitting"}]
    plan = Plan(TWO, "en", lines)
    assert plan.question_id == "overfitting"
    assert go_through(plan, 3) == ["a question", "their question", "feedback"]


def test_a_forgotten_feedback_becomes_due():
    plan = Plan([], "en")
    go_through(plan, 2)
    assert plan.step["step"] == "their question"
    plan.interviewer_said("Do you have a question for me?")
    assert not plan.feedback_is_due(config.SILENCE_SECONDS - 1) and plan.feedback_is_due(config.SILENCE_SECONDS + 1)

    plan.candidate_said()
    assert not plan.feedback_is_due(60)                          # the interviewer owes an answer
    plan.interviewer_said("It is a good job. Goodbye!")
    assert not plan.feedback_is_due(config.QUIET_BEFORE_FEEDBACK - 1) and plan.feedback_is_due(config.QUIET_BEFORE_FEEDBACK + 1)


def test_with_a_job_the_interviewer_answers_from_what_it_knows_about_the_company():
    for with_job, words in ((False, "there is no company"), (True, "works at the company")):
        plan = Plan([], "en", with_job=with_job)
        go_through(plan, 2)
        assert words in plan.step["do"] and "{" not in plan.step["do"]
