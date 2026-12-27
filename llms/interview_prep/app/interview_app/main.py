"""The app: the page, and the requests from three files. accounts.py: who is asking. jobs.py: the job they prepare for. interviews.py: the rest."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from interview_app import accounts, config, interviews, jobs, shared
from interview_app.accounts import Member
from interview_app.errors import answer_politely
from interview_app.questions import BANK, TOPICS

PAGE = Path(__file__).parent / "page"
ASK_AGAIN = {"Cache-Control": "no-cache"}   # the browser keeps a file, but asks every time whether it has changed


class PageFiles(StaticFiles):
    """Without ASK_AGAIN a browser may use old scripts for hours, and after an update people get a mixture of old and new ones."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(ASK_AGAIN)
        return response


@asynccontextmanager
async def lifespan(app):
    shared.database.open()
    yield
    shared.database.close()


app = FastAPI(title="Mock interview", lifespan=lifespan)
answer_politely(app)                                             # every failure becomes a code and a sentence
app.add_middleware(                                              # the signed cookie: who is asking
    SessionMiddleware,
    secret_key=config.SESSION_SECRET,
    max_age=config.SESSION_DAYS * 24 * 3600,
    same_site="lax",                                             # other pages cannot send requests in this person's name
    https_only=config.PUBLIC_URL.startswith("https"),
)
app.include_router(accounts.router)
app.include_router(jobs.router)
app.include_router(interviews.router)
app.mount("/page", PageFiles(directory=PAGE))


@app.get("/")
async def page():
    return FileResponse(PAGE / "index.html", headers=ASK_AGAIN)


@app.get("/privacy")
async def privacy():
    return FileResponse(PAGE / "privacy.html", headers=ASK_AGAIN)     # open to everybody: Google wants to see it too


@app.get("/health")
async def health():
    return {"ok": True, "login": config.LOGIN}                   # for the host: the app is alive. For the page: which button it shows


@app.get("/bank")
def bank(user: Member):
    """All questions with their points and lessons, and what an interview can be: its kind, how many questions, minutes and dollars."""
    kinds = {kind: [{"questions": n, "minutes": minutes, "dollars": dollars} for n, (minutes, dollars) in choices.items()]
             for kind, choices in config.KINDS.items()}
    return {"topics": TOPICS, "questions": BANK, "kinds": kinds}


@app.get("/progress")
def progress(user: Member):
    """For every question this person has answered: which points were there the last time, and how often it was asked."""
    latest = shared.database.latest_checks(user["id"])
    return {check["question_id"]: {"points": check["points"], "times": check["times"], "interview": check["interview_id"]} for check in latest}
