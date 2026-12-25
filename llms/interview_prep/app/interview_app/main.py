"""The app: start an interview, answer, read it at the end. Our code decides what comes next, the model writes the follow-up."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from openai import APIStatusError, APITimeoutError
from pydantic import BaseModel, Field

from interview_app import config
from interview_app.database import AlreadyAnswered, Database
from interview_app.interviewer import make_client, write_follow_up
from interview_app.limits import Budget, Refused, RequestLimit
from interview_app.questions import QUESTIONS, TOPICS, choose

log = logging.getLogger("uvicorn.error")
database = Database(config.DATABASE_URL)
client = make_client()
budget = Budget(config.DAILY_BUDGET)
request_limit = RequestLimit(config.REQUESTS_PER_MINUTE)


@asynccontextmanager
async def lifespan(app):
    database.open()
    yield
    database.close()


app = FastAPI(title="Mock interview", lifespan=lifespan)


class Start(BaseModel):
    topic: str
    language: Literal["hy", "en"]


class Answer(BaseModel):
    position: int                                                # which turn this answers: a double click cannot answer the next one
    text: str = Field(min_length=1, max_length=config.MAX_ANSWER_CHARS)


@app.get("/")
async def page():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/topics")
async def topics():
    return ["all", *TOPICS]


@app.post("/interviews")
def start(wish: Start, request: Request):                        # def, not async def: each request gets its own thread
    request_limit.check(request.client.host)
    if wish.topic not in ("all", *TOPICS):
        raise Refused(422, "bad_request", "There is no such topic.")
    ids = choose(wish.topic, config.QUESTIONS_PER_INTERVIEW)
    first = QUESTIONS[ids[0]][wish.language]
    interview_id = database.start_interview(wish.topic, wish.language, ids, first)
    return {"id": interview_id, "questions": len(ids), "turn": {"position": 1, "number": 1, "kind": "question", "asked": first}}


@app.post("/interviews/{interview_id}/answers")
def answer(interview_id: UUID, given: Answer, request: Request):
    request_limit.check(request.client.host)
    interview = find(interview_id)
    turn = interview["turns"][-1]
    if turn["answer"] is not None or turn["position"] != given.position:
        raise AlreadyAnswered

    # 1. what comes next? If the model fails here, nothing is saved and the visitor can send the same answer again
    following = what_comes_next(interview, turn, given.text)
    # 2. the answer and the next turn, in one transaction
    database.save_answer(interview_id, turn["position"], given.text, following)
    if following is None:
        return {"turn": None}
    number = interview["question_ids"].index(following["question_id"]) + 1
    return {"turn": {"position": turn["position"] + 1, "number": number, "kind": following["kind"], "asked": following["asked"]}}


@app.get("/interviews/{interview_id}")
def read(interview_id: UUID):
    """The whole interview. What a good answer contains is shown only after the end."""
    interview = find(interview_id)
    if interview["finished_at"]:
        interview["review"] = {i: {k: QUESTIONS[i][k] for k in ("checklist", "source")} for i in interview["question_ids"]}
    return interview


def what_comes_next(interview, turn, text):
    ids, now = interview["question_ids"], turn["question_id"]
    if turn["kind"] == "question":                               # every question gets exactly one follow-up
        asked = write_follow_up(QUESTIONS[now], text, interview["language"], client, budget)
        return {"question_id": now, "kind": "follow_up", "asked": asked}
    if now == ids[-1]:
        return None                                              # that was the last one
    following = ids[ids.index(now) + 1]
    return {"question_id": following, "kind": "question", "asked": QUESTIONS[following][interview["language"]]}


def find(interview_id):
    interview = database.read_interview(interview_id)
    if interview is None:
        raise Refused(404, "not_found", "There is no such interview.")
    return interview


# ---------------------------------------------------------------- when something goes wrong
def explain(error):
    """Every failure becomes a Refused: what the visitor may know, and nothing else."""
    if isinstance(error, Refused):
        return error
    if isinstance(error, AlreadyAnswered):
        return Refused(409, "already_answered", "This question already has an answer.")
    if isinstance(error, APITimeoutError):
        return Refused(504, "timeout", "The interviewer did not answer in time. Send your answer again.")
    if isinstance(error, APIStatusError) and error.status_code == 429:
        return Refused(503, "busy", "The interviewer is busy. Try again in a moment.", retry_after=20)
    if isinstance(error, APIStatusError) and error.status_code in (402, 403):    # our key is empty or not allowed
        return Refused(503, "unavailable", "The interviewer is not available right now. The owner has to fix this.")
    return Refused(500, "broken", "Something broke on our side. Send your answer again.")


@app.middleware("http")
async def say_no_politely(request, call_next):
    try:
        return await call_next(request)
    except Exception as error:
        refused = explain(error)
        # the type and the status, never the message: it can contain the candidate's answer
        log.error("%s %s -> %s: %s %s", request.method, request.url.path.split("/")[1], refused.code, type(error).__name__,
                  getattr(error, "status_code", ""))
        headers = {"Retry-After": str(refused.retry_after)} if refused.retry_after else None
        return JSONResponse({"error": refused.code, "message": refused.message}, refused.status, headers)


@app.exception_handler(RequestValidationError)
async def bad_request(request, error):
    return JSONResponse({"error": "bad_request", "message": f"Send an answer of 1 to {config.MAX_ANSWER_CHARS} characters."}, 422)
