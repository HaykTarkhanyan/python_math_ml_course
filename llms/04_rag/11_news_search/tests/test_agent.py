import json

from conftest import FakeClient, asks_for, make_hit, says

from news_search import agent, config
from news_search.ledger import read_ledger


def make_tools(searches):
    def search(query, date_from, date_to):
        searches.append((query, date_from, date_to))
        return [make_hit("a")]
    return agent.make_tools(search, lambda article_id: "x" * 20_000)


def test_searches_then_answers():
    searches = []
    client = FakeClient(asks_for("search_news", '{"query": "գին", "date_from": "2026-01-01"}'), says("Պատասխան [a]"))
    outcome = agent.run_agent(client, "?", make_tools(searches))
    assert searches == [("գին", "2026-01-01", None)]
    assert outcome["answer"] == "Պատասխան [a]" and outcome["steps"] == 2
    result = json.loads(client.requests[1]["messages"][-1]["content"])
    assert result[0]["id"] == "a" and result[0]["start"].startswith("word")


def test_a_broken_call_goes_back_to_the_model():
    client = FakeClient(asks_for("search_news", '{"query": '), asks_for("no_such_tool", "{}"), says("done"))
    agent.run_agent(client, "?", make_tools([]))
    assert "JSONDecodeError" in client.requests[1]["messages"][-1]["content"]
    assert "KeyError" in client.requests[2]["messages"][-1]["content"]


def test_the_last_step_has_no_tools(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 2)
    client = FakeClient(asks_for("search_news", '{"query": "a"}'), says("done"))
    assert agent.run_agent(client, "?", make_tools([]))["answer"] == "done"
    assert "tools" in client.requests[0] and "tools" not in client.requests[1]


def test_long_articles_are_cut_and_calls_are_logged():
    client = FakeClient(asks_for("read_article", '{"article_id": "a"}'), says("done"))
    outcome = agent.run_agent(client, "?", make_tools([]))
    assert len(json.loads(client.requests[1]["messages"][-1]["content"])) == config.MAX_ARTICLE_CHARS
    assert len(read_ledger()) == 2 and outcome["cost"] == 0.002
