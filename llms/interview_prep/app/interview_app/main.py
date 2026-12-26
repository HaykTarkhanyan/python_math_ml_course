"""The app: start an interview, hold it, read it at the end.

There are two kinds. Live: a conversation, see live.py. Question by question: our code decides what comes next, and a model only writes
the follow-up questions.
"""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Body, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from interview_app import config
from interview_app.database import AlreadyAnswered, Database
from interview_app.errors import answer_politely, log, report
from interview_app.interviewer import make_client, write_follow_up
from interview_app.limits import Budget, Refused, RequestLimit
from interview_app.live import LiveInterview, connect_to_model
from interview_app.questions import QUESTIONS, TOPICS, choose
from interview_app.voice import hear, speak

PAGE = Path(__file__).parent / "page"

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
app.mount("/page", StaticFiles(directory=PAGE))
answer_politely(app)                                             # every failure becomes a code and a sentence


class Start(BaseModel):
    topic: str
    language: Literal["hy", "en"]
    live: bool = False


class Answer(BaseModel):
    position: int                                                # which turn it answers: a double click cannot answer the next one
    text: str = Field(min_length=1, max_length=config.MAX_ANSWER_CHARS)


@app.get("/")
async def page():
    return FileResponse(PAGE / "index.html")


@app.get("/topics")
async def topics():
    return ["all", *TOPICS]


# ---------------------------------------------------------------- the interview
@app.post("/interviews")
def start(wanted: Start, request: Request):                      # def, not async def: each request gets its own thread
    request_limit.check(request.client.host)
    if wanted.topic not in ("all", *TOPICS):
        raise Refused(422, "bad_request", "There is no such topic.")

    if wanted.live:
        question_ids = choose(wanted.topic, config.LIVE_QUESTIONS)
        return {"id": database.start_interview(wanted.topic, wanted.language, question_ids)}

    question_ids = choose(wanted.topic, config.QUESTIONS_PER_INTERVIEW)
    first = ask_question(question_ids[0], wanted.language)
    interview_id = database.start_interview(wanted.topic, wanted.language, question_ids, first)
    return {
        "id": interview_id,
        "questions": len(question_ids),
        "turn": show(first, question_ids, position=1),
    }


@app.post("/interviews/{interview_id}/answers")
def answer(interview_id: UUID, given: Answer, request: Request):
    request_limit.check(request.client.host)
    interview = find(interview_id)
    if not interview["turns"]:
        raise Refused(422, "bad_request", "This is a live interview: it has no written answers.")
    turn = interview["turns"][-1]
    if turn["answer"] is not None or turn["position"] != given.position:
        raise AlreadyAnswered

    # 1. what comes next? If the model fails here, nothing is saved and the same answer can be sent again
    next_turn = what_comes_next(interview, turn, given.text)

    # 2. the answer and the next turn, in one transaction
    database.save_answer(interview_id, turn["position"], given.text, next_turn)
    return {"turn": next_turn and show(next_turn, interview["question_ids"], turn["position"] + 1)}


@app.get("/interviews/{interview_id}")
def read(interview_id: UUID):
    """What was said, and question by question what a good answer contains. That part is shown only after the end."""
    interview = find(interview_id)
    finished = interview["finished_at"] is not None
    talked_about = {said["question_id"] for said in [*interview["turns"], *interview["lines"]]}
    parts = []
    for question_id in interview["question_ids"]:
        if question_id not in talked_about:
            continue
        turns = [turn for turn in interview["turns"] if turn["question_id"] == question_id]
        part = {"turns": [{"asked": turn["asked"], "answer": turn["answer"]} for turn in turns]}
        if finished:
            part["question"] = QUESTIONS[question_id]["question"][interview["language"]]
            part["points"] = QUESTIONS[question_id]["points"][interview["language"]]
            part["lessons"] = QUESTIONS[question_id]["lessons"]
        parts.append(part)
    lines = [{"who": line["who"], "text": line["text"]} for line in interview["lines"]]
    return {"finished": finished, "lines": lines, "parts": parts}


@app.websocket("/interviews/{interview_id}/live")
async def live(browser: WebSocket, interview_id: UUID):
    """The conversation itself. Connecting again to an interview that has begun goes on where it stopped."""
    await browser.accept()
    try:
        interview = await asyncio.to_thread(find, interview_id)
        if interview["finished_at"] or interview["turns"]:
            raise AlreadyAnswered
        with budget.paying(config.LIVE_MAX_COST) as bill:
            bill.cost = 0.0                                      # until the model tells us what it has cost so far
            async with connect_to_model() as model:
                conversation = LiveInterview(browser, model, interview, database)
                try:
                    await conversation.run()
                finally:
                    bill.cost = conversation.cost
                    log.info("live interview: $%.3f", conversation.cost)
        await browser.close()
    except WebSocketDisconnect:
        pass                                                     # the candidate has left. What was said is saved
    except Exception as error:
        await browser.send_json({"type": "problem", "code": report(error, "live interview").code})
        await browser.close()


# ---------------------------------------------------------------- the voice
@app.get("/interviews/{interview_id}/turns/{position}/sound")
def sound(interview_id: UUID, position: int, request: Request):
    """The interviewer's voice. It reads only what this interview has asked, so nobody can make it say something else."""
    request_limit.check(request.client.host)
    for turn in find(interview_id)["turns"]:
        if turn["position"] == position:
            return Response(speak(turn["asked"], client, budget), media_type="audio/wav")
    raise Refused(404, "not_found", "This interview has no such question.")


@app.post("/interviews/{interview_id}/recordings")
def write_down(interview_id: UUID, recording: Annotated[bytes, Body()], request: Request):
    """What was said in a recording. It is not the answer yet: the candidate reads the text, corrects it and sends it."""
    request_limit.check(request.client.host)
    interview = find(interview_id)
    if interview["finished_at"]:
        raise AlreadyAnswered
    kind = request.headers.get("content-type", "audio/webm")
    return {"text": hear(recording, kind, interview["language"], client, budget)}


# ---------------------------------------------------------------- the plan
def what_comes_next(interview, turn, answer_text):
    """Every question gets exactly one follow-up, then comes the next question. After the last one: None."""
    question_ids, language = interview["question_ids"], interview["language"]
    question_id = turn["question_id"]

    if turn["kind"] == "question":
        asked = write_follow_up(QUESTIONS[question_id], answer_text, language, client, budget)
        return {"question_id": question_id, "kind": "follow_up", "asked": asked}

    done = question_ids.index(question_id) + 1
    if done == len(question_ids):
        return None
    return ask_question(question_ids[done], language)


def ask_question(question_id, language):
    return {"question_id": question_id, "kind": "question", "asked": QUESTIONS[question_id]["question"][language]}


def show(turn, question_ids, position):
    """What the page needs to know about a turn."""
    return {
        "position": position,
        "number": question_ids.index(turn["question_id"]) + 1,
        "kind": turn["kind"],
        "asked": turn["asked"],
    }


def find(interview_id):
    interview = database.read_interview(interview_id)
    if interview is None:
        raise Refused(404, "not_found", "There is no such interview.")
    return interview
