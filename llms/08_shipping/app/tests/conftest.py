"""The tests never touch the network, a real key or the real log: the fake model answers, in milliseconds."""
import os
import tempfile

# before the app is imported: a .env on this computer must not reach the tests
os.environ.update(MODEL="fake", OPENROUTER_API_KEY="", TAVILY_API_KEY="", LOG_DIR=tempfile.mkdtemp())

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from agent_app import config, main, request_log
from agent_app.fake_model import FakeClient
from agent_app.limits import Budget, RequestLimit


@pytest.fixture
def app(monkeypatch, tmp_path):
    """The app with fresh limits, an empty log and a fake model. Tests change what they need."""
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "requests.jsonl")
    monkeypatch.setattr(config, "RETRY_AFTER", 0)
    monkeypatch.setattr(main, "client", FakeClient(seconds=0))
    monkeypatch.setattr(main, "budget", Budget(cap=1.0))
    monkeypatch.setattr(main, "request_limit", RequestLimit(per_minute=10))
    request_log.start_log()
    return TestClient(main.app)


def ask(app, text="Is it raining in Gyumri?"):
    return app.post("/ask", json={"text": text})


def model_error(kind, status):
    """The exception the `openai` client raises for this HTTP status."""
    request = httpx.Request("POST", "https://model.example/chat")
    return kind("SECRET DETAILS", response=httpx.Response(status, request=request), body=None)


def model_timeout():
    return openai.APITimeoutError(request=httpx.Request("POST", "https://model.example/chat"))
