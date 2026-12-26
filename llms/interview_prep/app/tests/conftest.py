"""The tests use a real Postgres, the one in .env, but in a schema of their own that is thrown away. No models, no bill."""
import os
import tempfile
import uuid

import httpx
import openai
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

os.environ.update(MODEL="fake", OPENROUTER_API_KEY="", FAKE_SECONDS="0", SOUNDS=tempfile.mkdtemp())     # before the app is imported
from interview_app import config  # noqa: E402

if not config.DATABASE_URL:
    pytest.exit("DATABASE_URL is empty: copy .env.example to .env and fill it in", returncode=2)
SCHEMA = f"test_{uuid.uuid4().hex[:8]}"
REAL_URL = config.DATABASE_URL
config.DATABASE_URL = make_conninfo(REAL_URL, options=f"-c search_path={SCHEMA}")

from interview_app import main  # noqa: E402
from interview_app.fake_model import FakeClient, text_reply  # noqa: E402
from interview_app.limits import Budget, RequestLimit  # noqa: E402


@pytest.fixture(scope="session")
def server():
    with psycopg.connect(REAL_URL, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA {SCHEMA}")
        try:
            with TestClient(main.app) as client:                 # "with" runs the lifespan: it opens the database
                yield client
        finally:
            db.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


@pytest.fixture
def app(server, monkeypatch):
    """The app with fresh limits and a fake model. Tests change what they need."""
    monkeypatch.setattr(main, "client", FakeClient(seconds=0))
    monkeypatch.setattr(main, "budget", Budget(cap=10.0))
    monkeypatch.setattr(main, "request_limit", RequestLimit(per_minute=1000))
    return server


def start(app, topic="trees", language="en"):
    return app.post("/interviews", json={"topic": topic, "language": language}).json()


def answer(app, interview, position, text="It averages many trees."):
    return app.post(f"/interviews/{interview['id']}/answers", json={"position": position, "text": text})


def saved(app, interview):
    return app.get(f"/interviews/{interview['id']}").json()


def answers(app, interview):
    return [turn["answer"] for part in saved(app, interview)["parts"] for turn in part["turns"]]


def replies(*texts):
    return FakeClient([t if isinstance(t, Exception) else text_reply(t) for t in texts], seconds=0)


def model_error(kind, status):
    """The exception the `openai` client raises for this HTTP status."""
    request = httpx.Request("POST", "https://model.example/chat")
    return kind("SECRET DETAILS", response=httpx.Response(status, request=request), body=None)


def model_timeout():
    return openai.APITimeoutError(request=httpx.Request("POST", "https://model.example/chat"))
