"""An interview: start it, hold it, read it at the end, and the history of all of them.

There are three kinds. Live: a conversation, see live.py. Typed, or by voice: question by question, where our code decides what comes next and a
model only writes the follow-up questions.
"""
import asyncio
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Body, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field

from interview_app import config, shared
from interview_app.accounts import Member, member, signed_in
from interview_app.checks import check_interview, share
from interview_app.database import AlreadyAnswered
from interview_app.errors import log, report
from interview_app.interviewer import write_follow_up
from interview_app.jobs import find_job, for_the_interviewer, questions_of
from interview_app.limits import Refused
from interview_app.live import LiveInterview, connect_to_model
from interview_app.questions import BANK, TOPICS, choose
from interview_app.voice import hear, speak

router = APIRouter()


class Start(BaseModel):
    kind: Literal["live", "voice", "typed"]
    language: Literal["hy", "en"]
    questions: int = 3
    topics: list[Literal["job", *TOPICS]] = []
    job: str | None = None                                       # the id of a job, see jobs.py
    only: str | None = None                                      # practise this one question


class Answer(BaseModel):
    position: int                                                # which turn it answers: a double click cannot answer the next one
    text: str = Field(min_length=1, max_length=config.MAX_ANSWER_CHARS)


class Objection(BaseModel):
    question_id: str
    point: int = Field(ge=0)
    objected: bool


# ---------------------------------------------------------------- the interview
@router.post("/interviews")
def start(wanted: Start, user: Member):                          # def, not async def: each request gets its own thread
    if wanted.questions not in config.KINDS[wanted.kind]:
        raise Refused(422, "bad_request", f"Choose one of {list(config.KINDS[wanted.kind])} questions.")
    job = wanted.job and find_job(user, wanted.job)
    questions = pick_questions(wanted, job, user)
    first = None if wanted.kind == "live" else ask_question(questions[0], wanted.language)
    interview_id = shared.database.start_interview(
        user["id"], wanted.kind, wanted.language, questions, job and for_the_interviewer(job), first)
    return {"id": interview_id}


def pick_questions(wanted, job, user):
    everything = [*(questions_of(job) if job else []), *BANK]
    if wanted.only:
        questions = [question for question in everything if question["id"] == wanted.only]
    else:
        questions = [question for question in everything if question["topic"] in wanted.topics]
    if not questions:
        raise Refused(422, "no_topic", "Choose at least one topic.")
    shares = {check["question_id"]: share(check["points"]) for check in shared.database.latest_checks(user["id"])}
    return choose(questions, wanted.questions, shares)


@router.post("/interviews/{interview_id}/answers")
def answer(interview_id: UUID, given: Answer, user: Member):
    interview = find(user, interview_id)
    if interview["kind"] == "live":
        raise Refused(422, "bad_request", "This is a live interview: it has no written answers.")
    turn = interview["turns"][-1]
    if interview["finished_at"] or turn["answer"] is not None or turn["position"] != given.position:
        raise AlreadyAnswered

    # 1. what comes next? If the model fails here, nothing is saved and the same answer can be sent again
    next_turn = what_comes_next(interview, turn, given.text, user)

    # 2. the answer and the next turn, in one transaction
    shared.database.save_answer(interview_id, turn["position"], given.text, next_turn)
    return {"turn": next_turn and show_turn(next_turn, interview["questions"], turn["position"] + 1)}


@router.post("/interviews/{interview_id}/end")
def end(interview_id: UUID, user: Member):
    """The candidate has had enough. What was answered until now counts."""
    find(user, interview_id)
    shared.database.finish(interview_id)


@router.get("/interviews/{interview_id}")
def read(interview_id: UUID, user: Member):
    """What was said, and question by question what a good answer contains and how much of it was there. That part only after the end."""
    interview = find(user, interview_id)
    questions, turns = interview["questions"], interview["turns"]
    finished = interview["finished_at"] is not None
    talked_about = {said["question_id"] for said in [*turns, *interview["lines"]]}
    checks = {check["question_id"]: {"points": check["points"], "advice": check["advice"]} for check in interview["checks"]}

    parts = []
    for question in questions:
        if question["id"] not in talked_about:
            continue
        part = {"turns": [{"asked": turn["asked"], "answer": turn["answer"]} for turn in turns if turn["question_id"] == question["id"]]}
        if finished:
            part |= question
            part["check"] = checks.get(question["id"])
        parts.append(part)

    waiting = not finished and turns and turns[-1]["answer"] is None
    return {
        **about(interview),
        "waiting": show_turn(turns[-1], questions, turns[-1]["position"]) if waiting else None,
        "parts": parts,
        "dollars": shared.database.cost_of(interview_id) if finished else None,
        "lines": [{"who": line["who"], "text": line["text"]} for line in interview["lines"]],
    }


# ---------------------------------------------------------------- afterwards
@router.post("/interviews/{interview_id}/check")
def check(interview_id: UUID, user: Member):
    """Compare the answers with what a good answer contains. The page asks for this when it shows the review, and may ask again."""
    interview = find(user, interview_id)
    if not interview["finished_at"]:
        raise Refused(409, "not_finished", "The interview is not over yet.")
    check_interview(interview, user)


@router.put("/interviews/{interview_id}/objections")
def object_to(interview_id: UUID, objection: Objection, user: Member):
    find(user, interview_id)
    if not shared.database.object_to(interview_id, objection.question_id, objection.point, objection.objected):
        raise Refused(404, "not_found", "There is no such point.")


@router.get("/interviews")
def history(user: Member):
    return [{**about(interview), "checks": interview["checks"] or {}} for interview in shared.database.read_interviews(user["id"])]


@router.delete("/interviews/{interview_id}")
def delete(interview_id: UUID, user: Member):
    if not shared.database.delete_interview(user["id"], interview_id):
        raise Refused(404, "not_found", "There is no such interview.")


# ---------------------------------------------------------------- live
@router.websocket("/interviews/{interview_id}/live")
async def live(browser: WebSocket, interview_id: UUID):
    """The conversation itself. Connecting again to an interview that has begun goes on where it stopped."""
    await browser.accept()
    try:
        check_origin(browser)
        user = member(await asyncio.to_thread(signed_in, browser))
        interview = await asyncio.to_thread(find, user, interview_id)
        if interview["finished_at"] or interview["kind"] != "live":
            raise AlreadyAnswered
        bill = await asyncio.to_thread(open_bill, user, interview_id)
        try:
            async with connect_to_model() as model:
                await LiveInterview(browser, model, interview, bill).run()
        finally:
            await asyncio.to_thread(bill.settle)
            log.info("live interview: $%.3f", bill.cost)
        await browser.send_json({"type": "finished"})            # only now: the page asks for the check at once, and that needs the money back
        await browser.close()
    except WebSocketDisconnect:
        pass                                                     # the candidate has left. What was said is saved
    except Exception as error:
        await browser.send_json({"type": "problem", "code": report(error, "live interview").code})
        await browser.close()


def check_origin(browser):
    """A page of somebody else must not open a call with this person's cookie. Browsers always say where a WebSocket comes from."""
    origin = browser.headers.get("origin")
    if origin and urlsplit(origin).netloc != browser.headers["host"]:
        raise Refused(403, "signed_out", "This page may not open a call here.")


def open_bill(user, interview_id):
    """Set aside what this call may cost: as much as the person has left, but not more than one call is allowed."""
    most = max(config.LIVE_LEAST_MONEY, min(config.LIVE_MAX_COST, shared.budget.left(user)))
    bill = shared.budget.set_aside(user, "live", most, interview_id)
    bill.cost = 0.0                                              # until the model tells us what it has cost so far
    return bill


# ---------------------------------------------------------------- the voice
@router.get("/interviews/{interview_id}/turns/{position}/sound")
def sound(interview_id: UUID, position: int, user: Member):
    """The interviewer's voice. It reads only what this interview has asked, so nobody can make it say something else."""
    interview = find(user, interview_id)
    for turn in interview["turns"]:
        if turn["position"] == position:
            return Response(speak(turn["asked"], interview, user), media_type="audio/wav")
    raise Refused(404, "not_found", "This interview has no such question.")


@router.post("/interviews/{interview_id}/recordings")
def write_down(interview_id: UUID, recording: Annotated[bytes, Body()], request: Request, user: Member):
    """What was said in a recording. It is not the answer yet: the candidate reads the text, corrects it and sends it."""
    interview = find(user, interview_id)
    if interview["finished_at"]:
        raise AlreadyAnswered
    kind = request.headers.get("content-type", "audio/webm")
    return {"text": hear(recording, kind, interview, user)}


# ---------------------------------------------------------------- the plan
def what_comes_next(interview, turn, answer_text, user):
    """Every question gets exactly one follow-up, then comes the next question. After the last one: None."""
    questions, language = interview["questions"], interview["language"]
    number = [question["id"] for question in questions].index(turn["question_id"])

    if turn["kind"] == "question":
        asked = write_follow_up(questions[number], answer_text, interview, user)
        return {"question_id": turn["question_id"], "kind": "follow_up", "asked": asked}
    if number + 1 == len(questions):
        return None
    return ask_question(questions[number + 1], language)


def ask_question(question, language):
    return {"question_id": question["id"], "kind": "question", "asked": question["question"][language]}


# ---------------------------------------------------------------- what the page gets
def show_turn(turn, questions, position):
    index = [question["id"] for question in questions].index(turn["question_id"])
    return {
        "position": position,
        "number": index + 1,
        "difficulty": questions[index].get("difficulty"),        # interviews from before 27 December 2026 have none
        "of": len(questions),
        "kind": turn["kind"],
        "asked": turn["asked"],
    }


def about(interview):
    job = interview["job"]
    return {
        "id": interview["id"],
        "kind": interview["kind"],
        "language": interview["language"],
        "started_at": interview["started_at"],
        "finished": interview["finished_at"] is not None,
        "topics": list(dict.fromkeys(question["topic"] for question in interview["questions"])),
        "job": job and {"company": job["company"], "title": job["title"]},
    }


def find(user, interview_id):
    interview = shared.database.read_interview(user["id"], interview_id)
    if interview is None:
        raise Refused(404, "not_found", "There is no such interview.")
    return interview
