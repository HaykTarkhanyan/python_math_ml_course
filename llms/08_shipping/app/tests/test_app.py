"""The door: what a visitor gets when things go well, and in every way they can go wrong."""
import threading

import openai
import pytest
import requests
from conftest import ask, model_error, model_timeout

from agent_app import agent, config, main, tools
from agent_app.fake_model import FakeClient, text_reply, tool_reply
from agent_app.limits import Budget, RequestLimit
from agent_app.request_log import read_log


def test_health_does_not_call_the_model(app):
    assert app.get("/health").json() == {"ok": True}
    assert main.client.requests == []


def test_the_page_has_no_key_and_never_runs_the_answer_as_html(app):
    page = app.get("/").text
    assert "/ask" in page
    assert "sk-" not in page and "innerHTML =" not in page


def test_an_answer_and_its_log_line(app):
    main.client.replies = [text_reply("Yes, a little.")]
    reply = ask(app)
    assert (reply.status_code, reply.json()) == (200, {"answer": "Yes, a little."})
    line = read_log()[0]
    assert (line["outcome"], line["model_calls"], line["cost"]) == ("answered", 1, 0.0001)


def test_the_log_never_contains_the_question(app):
    ask(app, "My passport number is AN1234567, will it rain?")
    assert "AN1234567" not in config.LOG_FILE.read_text(encoding="utf-8")
    assert read_log()[0]["question_chars"] == 46


@pytest.mark.parametrize("text", ["", "x" * 501])
def test_a_bad_question_costs_nothing(app, text):
    reply = ask(app, text)
    assert (reply.status_code, reply.json()["error"]) == (422, "bad_question")
    assert main.client.requests == []


def test_the_eleventh_question_in_a_minute_is_refused(app):
    assert [ask(app).status_code for _ in range(11)] == [200] * 10 + [429]
    assert 1 <= int(ask(app).headers["Retry-After"]) <= 60
    assert len(main.client.requests) == 10


def test_when_all_places_are_taken_the_next_visitor_hears_it_at_once(app, monkeypatch):
    monkeypatch.setattr(main, "places", threading.BoundedSemaphore(1))
    main.places.acquire()
    reply = ask(app)
    assert (reply.status_code, reply.json()["error"]) == (503, "busy")
    main.places.release()
    assert ask(app).status_code == 200


def test_at_the_cap_the_next_call_is_not_made(app, monkeypatch):
    # every call reserves $0.002 and really costs $0.001: the cap of $0.005 has room for 4 calls
    monkeypatch.setattr(main, "client", FakeClient(seconds=0, cost=0.001))
    monkeypatch.setattr(main, "budget", Budget(cap=0.005))
    replies = [ask(app) for _ in range(6)]
    assert [reply.status_code for reply in replies] == [200] * 4 + [503] * 2
    assert replies[-1].json()["error"] == "budget"
    assert len(main.client.requests) == 4


@pytest.mark.parametrize("error, status, code, cost", [
    (model_timeout(), 504, "timeout", 0.002),                                    # we may have to pay for it
    (model_error(openai.APIStatusError, 402), 503, "unavailable", 0),            # our key is empty
    (model_error(openai.AuthenticationError, 401), 500, "broken", 0),            # our key is wrong
    (model_error(openai.InternalServerError, 502), 500, "broken", 0.002),
])
def test_when_the_model_fails(app, error, status, code, cost):
    main.client.replies = [error]
    reply = ask(app)
    assert (reply.status_code, reply.json()["error"]) == (status, code)
    assert "SECRET" not in reply.text and "SECRET" not in config.LOG_FILE.read_text(encoding="utf-8")
    assert read_log()[0]["cost"] == cost
    assert main.budget.reserved == 0


def test_a_busy_model_is_asked_once_more(app):
    busy = model_error(openai.RateLimitError, 429)
    main.client.replies = [busy, text_reply("Now it works.")]
    assert ask(app).json() == {"answer": "Now it works."}
    assert (read_log()[0]["retries"], read_log()[0]["cost"]) == (1, 0.0001)      # the refused call was free

    main.client.replies = [busy, busy]
    reply = ask(app)
    assert (reply.status_code, reply.json()["error"]) == (503, "busy")


def test_a_broken_tool_is_news_for_the_model_not_a_crash(app, monkeypatch):
    def no_network(*args, **kwargs):
        raise requests.ConnectionError
    monkeypatch.setattr(tools.web, "get", no_network)
    main.client.replies = [tool_reply("get_weather", '{"city": "Gyumri"}'), text_reply("The weather service is down.")]
    assert ask(app).status_code == 200
    assert "get_weather failed: ConnectionError" in main.client.requests[1]["messages"][-1]["content"]
    assert read_log()[0]["tool_errors"] == ["get_weather ConnectionError"]


def test_an_error_page_is_not_a_forecast(app, monkeypatch):
    error_page = requests.Response()
    error_page.status_code = 429
    monkeypatch.setattr(tools.web, "get", lambda *args, **kwargs: error_page)
    main.client.replies = [tool_reply("get_weather", '{"city": "Gyumri"}'), text_reply("I cannot reach the weather service.")]
    assert ask(app).status_code == 200
    assert read_log()[0]["tool_errors"] == ["get_weather HTTPError 429"]


def test_an_agent_that_never_answers_is_stopped(app):
    main.client.replies = [tool_reply("no_such_tool", "{}") for _ in range(9)]
    assert ask(app).status_code == 504
    assert len(main.client.requests) == config.MAX_STEPS


def test_a_missing_key_stops_the_start(monkeypatch):
    monkeypatch.setattr(config, "MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "MODEL_KEY", "")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        agent.make_client()
