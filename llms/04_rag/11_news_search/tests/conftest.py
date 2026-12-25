"""Shared test data: a few invented articles, and a model that answers from a script. No network, no GPU."""
from types import SimpleNamespace

import pytest

from news_search import config


def make_hit(article_id, words=20, title=None, published="2026-03-01T10:00:00"):
    title = title or f"Headline {article_id}"
    return {"chunk": 0, "article_id": article_id, "title": title, "published": published, "url": f"https://example.com/{article_id}/",
            "text": f"{title}\n\n" + " ".join(["word"] * words)}


@pytest.fixture
def hits():
    return [make_hit("a"), make_hit("b"), make_hit("a"), make_hit("c"), make_hit("d")]


@pytest.fixture(autouse=True)
def temporary_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(config, "LEDGER_PATH", tmp_path / "calls.jsonl")


class FakeReply(SimpleNamespace):
    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content, "tool_calls": [
            {"id": call.id, "type": "function",
             "function": {"name": call.function.name, "arguments": call.function.arguments}} for call in self.tool_calls]}


def says(text):
    return FakeReply(content=text, tool_calls=None)


def asks_for(name, arguments):
    call = SimpleNamespace(id="call_1", function=SimpleNamespace(name=name, arguments=arguments))
    return FakeReply(content=None, tool_calls=[call])


class FakeClient:
    """Plays its replies in order and keeps every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=0.001)
        return SimpleNamespace(choices=[SimpleNamespace(message=self.replies.pop(0))], usage=usage)
