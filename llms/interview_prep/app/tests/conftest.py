"""The tests use a real Postgres, the one in .env, but in a schema of their own that is thrown away. No models, no bill, no Google."""
import json
import os
import tempfile
import uuid

import httpx
import openai
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

# before the app is imported
os.environ.update(MODEL="fake", OPENROUTER_API_KEY="", FAKE_SECONDS="0", SOUNDS=tempfile.mkdtemp(), LOGIN="demo", CLASS_CODE="")
from interview_app import config  # noqa: E402

if not config.DATABASE_URL:
    pytest.exit("DATABASE_URL is empty: copy .env.example to .env and fill it in", returncode=2)
SCHEMA = f"test_{uuid.uuid4().hex[:8]}"
REAL_URL = config.DATABASE_URL
config.DATABASE_URL = make_conninfo(REAL_URL, options=f"-c search_path={SCHEMA}")

from interview_app import main, shared  # noqa: E402
from interview_app.fake_model import FakeClient, text_reply  # noqa: E402
from interview_app.limits import Budget, RequestLimit, payer  # noqa: E402


@pytest.fixture(scope="session")
def server():
    with psycopg.connect(REAL_URL, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA {SCHEMA}")
        try:
            with TestClient(main.app):                           # "with" runs the lifespan: it opens the database
                yield
        finally:
            db.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


@pytest.fixture
def world(server, monkeypatch):
    """The app with a fake model, fresh limits and no money spent. Tests change what they need."""
    shared.database.do("DELETE FROM costs")
    monkeypatch.setattr(shared, "client", FakeClient(seconds=0))
    monkeypatch.setattr(shared, "budget", Budget(shared.database, daily=10.0, monthly=10.0))
    monkeypatch.setattr(shared, "request_limit", RequestLimit(per_minute=1000))
    monkeypatch.setattr(shared, "code_limit", RequestLimit(per_minute=1000))


@pytest.fixture
def app(world):
    """A browser in which a new person has signed in."""
    return somebody("Ani")


def somebody(name):
    """Another browser, another person. What Google would have done, done by hand."""
    browser = TestClient(main.app)
    user = shared.database.sign_in(f"google-{uuid.uuid4()}", name)
    browser.cookies.set("session", signed({"user": str(user["id"])}))
    browser.user = user
    return browser


def signed(session):
    from base64 import b64encode

    import itsdangerous
    return itsdangerous.TimestampSigner(config.SESSION_SECRET).sign(b64encode(json.dumps(session).encode())).decode()


def start(app, topics=("trees",), language="en", kind="typed", questions=3, **more):
    """A new interview, as the page sees it."""
    wanted = {"kind": kind, "language": language, "topics": list(topics), "questions": questions, **more}
    return read(app, app.post("/interviews", json=wanted).json())


def read(app, interview):
    return app.get(f"/interviews/{interview['id']}").json()


def answer(app, interview, position, text="It averages many trees."):
    return app.post(f"/interviews/{interview['id']}/answers", json={"position": position, "text": text})


def go_through(app, interview, text="It averages many trees."):
    """Answers everything, until the end."""
    for position in range(1, 2 * interview["waiting"]["of"] + 1):
        answer(app, interview, position, text)
    return read(app, interview)


def answers(app, interview):
    return [turn["answer"] for part in read(app, interview)["parts"] for turn in part["turns"]]


def replies(*texts):
    """A model that says these things, one after the other. A dict is a filled-in form."""
    return FakeClient([t if isinstance(t, Exception) else text_reply(t if isinstance(t, str) else json.dumps(t)) for t in texts], seconds=0)


def spent(app):
    return shared.database.spent(payer(app.user))[1]


def model_error(kind, status):
    """The exception the `openai` client raises for this HTTP status."""
    request = httpx.Request("POST", "https://model.example/chat")
    return kind("SECRET DETAILS", response=httpx.Response(status, request=request), body=None)


def model_timeout():
    return openai.APITimeoutError(request=httpx.Request("POST", "https://model.example/chat"))
