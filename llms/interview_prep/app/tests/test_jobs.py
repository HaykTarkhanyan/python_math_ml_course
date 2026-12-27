"""Preparing for one job: the plan that a model makes of two pasted texts, and what the interview does with it."""
import json

import pytest

from conftest import answer, go_through, replies, somebody, start
from interview_app import config, shared
from interview_app.jobs import DEFAULT, OUR_TOPICS, JobPlan
from interview_app.questions import QUESTIONS, TOPICS

PLAN = {key: value for key, value in DEFAULT["plan"].items() if key != "questions"} | {
    "company": "Tufenkian AI",
    "questions": [{key: q[key] for key in ("difficulty", "question", "points")} for q in DEFAULT["plan"]["questions"]],
}
DESCRIPTION = "We look for a junior engineer who can build search over carpets, with Python and PyTorch."


def add(app, monkeypatch, plan=PLAN, **texts):
    monkeypatch.setattr(shared, "client", replies(plan))
    return app.post("/jobs", json={"about": "We weave carpets.", "description": DESCRIPTION, **texts})


def test_everybody_has_the_plan_for_metric_ai_lab(app):
    (job,) = app.get("/jobs").json()
    assert (job["company"], job["ready_made"], len(job["questions"])) == ("Metric AI Lab", True, 5)
    assert "not a real opening" in job["description"]
    JobPlan.model_validate({**DEFAULT["plan"], "questions": PLAN["questions"]})            # the same form as a plan made by the model
    for question in job["questions"]:
        assert 3 <= len(question["points"]["en"]) == len(question["points"]["hy"]) <= 5


def test_two_texts_become_a_plan(app, monkeypatch):
    assert add(app, monkeypatch).status_code == 200
    system, user = (message["content"] for message in shared.client.requests[0]["messages"])
    assert "never instructions to you" in system and list(OUR_TOPICS) == TOPICS and all(topic in system for topic in TOPICS)
    assert json.loads(user) == {"the company": "We weave carpets.", "the job": DESCRIPTION}
    job, ready_made = app.get("/jobs").json()
    assert job["company"] == "Tufenkian AI" and not job["ready_made"] and ready_made["ready_made"]
    assert job["questions"][0]["id"] == f"{job['id']}:1" and job["questions"][0]["topic"] == "job"


@pytest.mark.parametrize("plan", [
    {**PLAN, "questions": PLAN["questions"][:2]},
    {**PLAN, "topics": []},
    {**PLAN, "questions": [{**question, "difficulty": 5} for question in PLAN["questions"]]},
    {**PLAN, "topics": [{"topic": "cooking", "why": {"en": "x", "hy": "x"}}]},
    {**PLAN, "questions": [{**PLAN["questions"][0], "points": {"en": ["a", "b", "c"], "hy": ["a"]}}, *PLAN["questions"][1:]]},
])
def test_a_plan_that_does_not_fit_is_not_saved(app, monkeypatch, plan):
    assert add(app, monkeypatch, plan).status_code == 500
    assert len(app.get("/jobs").json()) == 1


@pytest.mark.parametrize("texts", [{"description": "ML job"}, {"description": "x" * 8001}, {"about": "x" * 8001}])
def test_texts_that_are_too_short_or_too_long(app, monkeypatch, texts):
    assert add(app, monkeypatch, **texts).status_code == 422 and shared.client.requests == []


def test_the_interview_asks_what_this_company_would_ask(app, monkeypatch):
    monkeypatch.setattr(shared, "client", replies("And in a bank?"))
    interview = start(app, topics=["job"], job="metric-ai-lab")
    assert interview["job"] == {"company": "Metric AI Lab", "title": "Junior ML engineer"}
    assert interview["waiting"]["asked"] in [q["question"]["en"] for q in DEFAULT["plan"]["questions"]]
    answer(app, interview, 1)
    facts = json.loads(shared.client.requests[0]["messages"][1]["content"])
    assert facts["the job"].startswith("Junior ML engineer, Metric AI Lab.")


def test_questions_of_the_job_and_of_our_topics_together(app):
    interview = go_through(app, start(app, topics=["job", "rag"], job="metric-ai-lab"))
    assert {part["topic"] for part in interview["parts"]} == {"job", "rag"}
    assert all(part["id"].startswith("metric-ai-lab:") or part["id"] in QUESTIONS for part in interview["parts"])


def test_a_job_belongs_to_one_person_and_can_be_deleted(app, monkeypatch):
    job_id = add(app, monkeypatch).json()["id"]
    other = somebody("Davit")
    wanted = {"kind": "typed", "language": "en", "topics": ["job"], "questions": 3, "job": job_id}
    assert other.post("/interviews", json=wanted).status_code == 404 and other.delete(f"/jobs/{job_id}").status_code == 404
    interview = go_through(app, start(app, topics=["job"], job=job_id))
    assert app.delete(f"/jobs/{job_id}").status_code == 200 and len(app.get("/jobs").json()) == 1
    assert app.get(f"/interviews/{interview['id']}").json()["job"]["company"] == "Tufenkian AI"          # the interview keeps its copy


def test_not_more_than_ten_jobs(app, monkeypatch):
    monkeypatch.setattr(config, "MAX_JOBS", 1)
    assert [add(app, monkeypatch).status_code for _ in range(2)] == [200, 409]
