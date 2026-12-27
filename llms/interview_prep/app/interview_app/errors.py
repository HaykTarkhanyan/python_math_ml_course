"""When something goes wrong: a code for the page, a sentence for people, the reason for our log."""
import logging

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import APIStatusError, APITimeoutError
from websockets.exceptions import ConnectionClosed, InvalidStatus

from interview_app import config
from interview_app.database import AlreadyAnswered
from interview_app.limits import Refused

log = logging.getLogger("uvicorn.error")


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
    if isinstance(error, (ConnectionClosed, ConnectionError)):
        return Refused(503, "connection_lost", "The connection to the interviewer broke. Join again to go on.")
    status = error.response.status_code if isinstance(error, InvalidStatus) else getattr(error, "status_code", None)
    if status in (402, 403):                                     # our key is empty or not allowed
        return Refused(503, "unavailable", "The interviewer is not available right now. The owner has to fix this.")
    return Refused(500, "broken", "Something broke on our side. Send your answer again.")


def report(error, where):
    """The reason goes to our log: the type and the status, never the message. That can contain what the candidate said."""
    refused = explain(error)
    log.error("%s: %s, because of %s %s", where, refused.code, type(error).__name__, getattr(error, "status_code", ""))
    return refused


def answer_politely(app):
    @app.middleware("http")
    async def catch_everything(request, call_next):
        try:
            return await call_next(request)
        except Exception as error:
            refused = report(error, f"{request.method} {request.url.path}")
            headers = {"Retry-After": str(refused.retry_after)} if refused.retry_after else None
            return JSONResponse({"error": refused.code, "message": refused.message}, refused.status, headers)

    @app.exception_handler(RequestValidationError)
    async def bad_request(request, error):
        wrong = ", ".join(str(problem["loc"][-1]) for problem in error.errors())         # the names of the fields, never what was in them
        message = f"This does not fit: {wrong}. An answer has 1 to {config.MAX_ANSWER_CHARS} characters."
        return JSONResponse({"error": "bad_request", "message": message}, 422)
