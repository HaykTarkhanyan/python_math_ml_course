"""The app: one page, one question at a time, and a door that can say no."""
import threading
import time
import traceback
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from openai import APIStatusError, APITimeoutError
from pydantic import BaseModel, Field

from agent_app import config
from agent_app.agent import Run, answer_question, make_client
from agent_app.limits import Budget, Refused, RequestLimit
from agent_app.request_log import spent_today, start_log, write_line

start_log()
app = FastAPI(title="Weather agent")
client = make_client()
budget = Budget(config.DAILY_BUDGET, already_spent=spent_today())
request_limit = RequestLimit(config.QUESTIONS_PER_MINUTE)
places = threading.BoundedSemaphore(config.MAX_AT_ONCE)


class Question(BaseModel):
    text: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)


@app.get("/")
async def page():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health")
async def health():                         # the host asks every few seconds: never call the model here
    return {"ok": True}


@app.post("/ask")
def ask(question: Question, request: Request):       # def, not async def: each question gets its own thread
    run, started = Run(), time.perf_counter()
    try:
        # 1. may this visitor ask, and is there a free place?
        request_limit.check(request.client.host)
        if not places.acquire(blocking=False):
            raise Refused(503, "busy", "Too many people are asking right now. Try again in a moment.", retry_after=5)

        # 2. the agent
        try:
            answer = answer_question(question.text, client, budget, run)
        finally:
            places.release()
        write_line(200, "answered", time.perf_counter() - started, question.text, run)
        return {"answer": answer}

    # 3. whatever went wrong: a clear sentence for the visitor, the reason for our log
    except Exception as error:
        refused = explain(error)
        write_line(refused.status, refused.code, time.perf_counter() - started, question.text, run, reason(error))
        headers = {"Retry-After": str(refused.retry_after)} if refused.retry_after else None
        return JSONResponse({"error": refused.code, "message": refused.message}, refused.status, headers)


def explain(error):
    """Every failure becomes a Refused: what the visitor may know, and nothing else."""
    if isinstance(error, Refused):
        return error
    if isinstance(error, APITimeoutError):
        return Refused(504, "timeout", "The model did not answer in time. Please try again.")
    if isinstance(error, APIStatusError) and error.status_code == 429:
        return Refused(503, "busy", "The model is busy. Try again in a moment.", retry_after=20)
    if isinstance(error, APIStatusError) and error.status_code in (402, 403):    # our key is empty or not allowed
        return Refused(503, "unavailable", "This demo cannot answer right now. Its owner has to fix this.")
    return Refused(500, "broken", "Something broke on our side. It is not your question's fault.")


def reason(error):
    # the type, the status and the place in our code. Not the message: it can contain the visitor's text
    if isinstance(error, Refused):
        return error.code
    place = traceback.extract_tb(error.__traceback__)[-1]
    status = getattr(error, "status_code", "")
    return f"{type(error).__name__} {status} at {Path(place.filename).name}:{place.lineno}".replace("  ", " ")


@app.exception_handler(RequestValidationError)
async def bad_question(request, error):
    message = f"Send a question of 1 to {config.MAX_QUESTION_CHARS} characters."
    return JSONResponse({"error": "bad_question", "message": message}, 422)
