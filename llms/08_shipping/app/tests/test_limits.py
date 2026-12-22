"""The two limits on their own."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_app import request_log
from agent_app.agent import Run
from agent_app.limits import Budget, Refused, RequestLimit


def test_visitors_are_counted_separately():
    limit = RequestLimit(per_minute=1)
    limit.check("a")
    limit.check("b")
    with pytest.raises(Refused):
        limit.check("a")


def test_after_a_minute_the_visitor_may_ask_again(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("agent_app.limits.time.monotonic", lambda: now[0])
    limit = RequestLimit(per_minute=1)
    limit.check("a")
    now[0] += 60
    limit.check("a")


def test_running_calls_count_too():
    # 3 calls are running, none has finished: nothing is spent yet, but the money is promised
    budget = Budget(cap=0.006)
    for _ in range(3):
        budget.reserve(0.002)
    with pytest.raises(Refused):
        budget.reserve(0.002)


def test_a_crowd_cannot_break_the_cap():
    budget = Budget(cap=0.010)

    def one_call(_):
        try:
            budget.reserve(0.002)
        except Refused:
            return 0
        budget.settle(0.002, 0.002)
        return 1

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(one_call, range(200))) == 5
    assert budget.spent == pytest.approx(0.010)


def test_a_new_day_starts_at_zero(monkeypatch):
    budget = Budget(cap=0.002, already_spent=0.002)
    monkeypatch.setattr("agent_app.limits.today", lambda: "2030-01-01")
    budget.reserve(0.002)


def test_after_a_restart_the_cap_remembers(app):
    request_log.write_line(200, "answered", 1.0, "hello", Run(cost=0.25))
    assert request_log.spent_today() == 0.25
