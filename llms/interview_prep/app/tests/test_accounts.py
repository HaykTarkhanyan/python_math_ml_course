"""Who may come in, and who sees what."""
import subprocess
import sys

import pytest
from authlib.integrations.starlette_client import OAuthError
from fastapi.testclient import TestClient

from conftest import answer, go_through, somebody, spent, start
from interview_app import accounts, config, main, shared

EVERYTHING = ["/me", "/bank", "/progress", "/jobs", "/interviews"]


@pytest.mark.parametrize("path", EVERYTHING)
def test_without_signing_in_there_is_only_the_page(world, path):
    stranger = TestClient(main.app)
    assert [stranger.get(open_to_all).status_code for open_to_all in ("/", "/privacy", "/health")] == [200, 200, 200]
    assert (stranger.get(path).status_code, stranger.get(path).json()["error"]) == (401, "signed_out")


def test_after_an_update_nobody_gets_old_scripts(world):
    browser = TestClient(main.app)
    for path in ("/", "/page/app.js", "/page/style.css", "/page/views/practice.js"):
        first = browser.get(path)
        assert first.headers["cache-control"] == "no-cache", path
    again = browser.get("/page/app.js", headers={"If-None-Match": browser.get("/page/app.js").headers["etag"]})
    assert (again.status_code, again.headers["cache-control"], again.content) == (304, "no-cache", b"")       # not changed: nothing to send


def test_a_cookie_that_was_changed_is_worth_nothing(app):
    app.cookies.set("session", app.cookies["session"][:-3] + "abc")
    assert app.get("/me").status_code == 401


def test_nobody_sees_the_interviews_of_somebody_else(app):
    interview = start(app)
    answer(app, interview, 1)
    other = somebody("Davit")
    path = f"/interviews/{interview['id']}"
    requests = [other.get(path), other.delete(path), answer(other, interview, 2), other.get(f"{path}/turns/1/sound"), other.post(f"{path}/end"),
                other.post(f"{path}/check"), other.post(f"{path}/recordings", content=b"sound")]
    assert {reply.status_code for reply in requests} == {404}
    assert other.get("/interviews").json() == [] and len(app.get("/interviews").json()) == 1


# ---------------------------------------------------------------- the class code
def test_the_class_code_is_asked_once(app, monkeypatch):
    monkeypatch.setattr(config, "CLASS_CODE", "Gradient-27")
    assert app.get("/me").json()["needs_code"] and app.get("/bank").json()["error"] == "no_code"
    assert app.post("/me/code", json={"code": "gradient"}).json()["error"] == "wrong_code"
    assert app.post("/me/code", json={"code": " gradient-27 "}).status_code == 200
    assert not app.get("/me").json()["needs_code"] and app.get("/bank").status_code == 200


def test_nobody_tries_out_a_thousand_codes(app, monkeypatch):
    monkeypatch.setattr(config, "CLASS_CODE", "Gradient-27")
    monkeypatch.setattr(shared, "code_limit", main.shared.RequestLimit(per_minute=3))
    assert [app.post("/me/code", json={"code": str(n)}).status_code for n in range(4)] == [403, 403, 403, 429]


# ---------------------------------------------------------------- Google
@pytest.fixture
def google(monkeypatch):
    """Google's side: whoever comes back from there is the person in `person`."""
    person = {"sub": "12345", "name": "Ani Example", "given_name": "Ani"}

    async def exchange(request):
        if "sub" not in person:
            raise OAuthError("access_denied")
        return {"userinfo": person}

    monkeypatch.setattr(config, "LOGIN", "google")
    monkeypatch.setattr(accounts.oauth.google, "authorize_access_token", exchange)
    return person


def test_who_comes_back_from_google_is_signed_in(world, google):
    browser = TestClient(main.app)
    assert browser.get("/login/done?code=1", follow_redirects=False).headers["location"] == "/"
    assert browser.get("/me").json()["name"] == "Ani"
    first = browser.cookies["session"]

    again = TestClient(main.app)                                 # another computer, the same person
    again.get("/login/done?code=2", follow_redirects=False)
    interview = start(again)
    answer(again, interview, 1)
    assert first and browser.get(f"/interviews/{interview['id']}").status_code == 200
    browser.post("/logout")
    assert browser.get("/me").status_code == 401 and again.get("/me").status_code == 200


def test_who_cancels_at_google_comes_back_to_the_page(world, google):
    google.clear()
    browser = TestClient(main.app)
    assert browser.get("/login/done?error=access_denied", follow_redirects=False).headers["location"] == "/#/login_failed"
    assert browser.get("/me").status_code == 401


# ---------------------------------------------------------------- leaving
def test_deleting_the_account_deletes_everything_but_not_what_was_spent(app):
    go_through(app, start(app))
    with shared.budget.paying(app.user, "job") as bill:
        bill.cost = 0.01
    assert app.delete("/me").status_code == 200 and app.get("/me").status_code == 401
    assert shared.database.read_interviews(app.user["id"]) == []
    back = shared.database.sign_in(app.user["google_id"], "Ani")
    assert back["id"] != app.user["id"] and spent(app) == 0.01   # no new allowance for whoever signs in again


# ---------------------------------------------------------------- what must never go online by mistake
@pytest.mark.parametrize("settings, words", [
    ({"HOST": "0.0.0.0"}, "LOGIN=demo lets anybody in"),
    ({"LOGIN": "google"}, "GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, CLASS_CODE"),
    ({"LOGIN": "google", "GOOGLE_CLIENT_ID": "x", "GOOGLE_CLIENT_SECRET": "x", "CLASS_CODE": "x"}, "SESSION_SECRET"),
    ({"LOGIN": "google", "GOOGLE_CLIENT_ID": "x", "GOOGLE_CLIENT_SECRET": "x", "CLASS_CODE": "x", "HOST": "0.0.0.0"}, "PUBLIC_URL"),
])
def test_the_app_does_not_start_with_an_open_door(settings, words):
    import os
    done = subprocess.run([sys.executable, "-c", "from interview_app import config; config.check()"],
                          capture_output=True, text=True, env={**os.environ, "SESSION_SECRET": "short", **settings})
    assert done.returncode == 1 and words in done.stderr
