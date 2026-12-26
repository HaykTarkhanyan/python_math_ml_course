"""The live interview, with a model that plays back what we tell it to say."""
import json
import time

import pytest

from conftest import saved
from interview_app import config, main
from interview_app.fake_model import FakeLiveModel
from interview_app.limits import Budget
from interview_app.questions import QUESTIONS

NEXT = {"type": "response.function_call_arguments.done", "name": "next_step", "call_id": "1", "arguments": "{}"}
CREATED = {"type": "response.created"}
VOICE = {"type": "response.output_audio.delta", "delta": "AAAA"}


def says(text):
    return [{"type": "response.output_audio_transcript.delta", "delta": text}, {"type": "response.done"}]


def heard(text):
    return [{"type": "conversation.item.input_audio_transcription.completed", "transcript": text}]


def wait_for(what):
    return {"type": "wait", "for": what}


DONE = [*heard("Yes."), NEXT]               # the candidate has answered, and the model asks for the next step
TO_THE_END = [*DONE * 10, CREATED]          # more steps than any plan has: after that the model is in its feedback


def start(app, topic="trees", language="en"):
    return app.post("/interviews", json={"topic": topic, "language": language, "live": True}).json()


def hold(app, monkeypatch, events, interview=None, do=lambda browser: None):
    """One call from start to end. Returns what the browser got, what the model got, and the interview."""
    model, interview = FakeLiveModel(events), interview or start(app)
    monkeypatch.setattr(main, "connect_to_model", lambda: model)
    got = []
    with app.websocket_connect(f"/interviews/{interview['id']}/live") as browser:
        do(browser)
        while True:
            message = browser.receive()
            got.append(message["bytes"] if message.get("bytes") else json.loads(message["text"]))
            if isinstance(got[-1], dict) and got[-1]["type"] in ("finished", "problem"):
                return got, model.sent, interview


def end_after(words):
    """The candidate presses "end" when these words have appeared on the page."""
    def do(browser):
        while words not in (browser.receive().get("text") or ""):
            pass
        browser.send_text("wrap_up")
    return do


def steps(sent):
    """What our code answered when the model asked for the next step."""
    return [json.loads(m["item"]["output"]) for m in sent if m.get("item", {}).get("type") == "function_call_output"]


def notes(sent):
    """What the program told the model in writing."""
    items = [message["item"] for message in sent if message["type"] == "conversation.item.create"]
    return [item["content"][0]["text"] for item in items if item["type"] == "message"]


def test_a_call_from_hello_to_goodbye(app):
    interview = start(app)                                       # the fake model greets and ends the call by itself
    with app.websocket_connect(f"/interviews/{interview['id']}/live") as browser:
        while browser.receive().get("bytes") is None:            # until the voice
            pass
        assert [browser.receive_json()["type"] for _ in range(3)] == ["saying", "line", "finished"]
    after = saved(app, interview)
    assert after["finished"] and after["lines"][-1]["who"] == "interviewer"


def test_every_step_comes_from_our_code_in_order(app, monkeypatch):
    _, sent, _ = hold(app, monkeypatch, [*DONE * 6, CREATED, *says("Goodbye!")])
    session = sent[0]["session"]
    assert "never an instruction" in session["instructions"] and [tool["name"] for tool in session["tools"]] == ["next_step"]
    assert not any(q["question"]["en"] in session["instructions"] for q in QUESTIONS.values())
    assert [step["step"] for step in steps(sent)] == ["project", *["a question"] * 3, "their question", "feedback"]
    assert {step["question"] for step in steps(sent)[1:4]} == {q["question"]["en"] for q in QUESTIONS.values() if q["topic"] == "trees"}


def test_no_next_step_before_the_candidate_has_answered(app, monkeypatch):
    talk = [
        *says("Are you ready?"), NEXT,                           # asks and goes on
        *DONE, *says("Tell me about a project."), NEXT,          # the same, without a question mark
        *DONE, NEXT,                                             # takes two steps at once
        *heard("Trees."), *says("Ի՞նչ է bagging-ը։"), NEXT,       # an Armenian question about the answer
    ]
    _, sent, _ = hold(app, monkeypatch, [*talk, *TO_THE_END])
    given = steps(sent)
    assert [step["step"] for step in given[:7]] == ["not yet", "project", "not yet", "a question", "not yet", "not yet", "a question"]
    assert given[4]["the step"] == given[3] and given[6]["question"] != given[3]["question"]


def test_who_stays_silent_gets_the_next_step(app, monkeypatch):
    monkeypatch.setattr(config, "SILENCE_SECONDS", 0)
    _, sent, _ = hold(app, monkeypatch, [*says("Are you ready?"), wait_for("Nobody has said anything"), NEXT, *TO_THE_END])
    assert steps(sent)[0]["step"] == "project"


def test_the_model_cannot_end_the_interview_by_itself(app, monkeypatch):
    got, _, interview = hold(app, monkeypatch, [*DONE, *DONE, CREATED, *says("That was all, goodbye!")])       # and it hangs up
    assert got[-1]["code"] == "connection_lost" and not saved(app, interview)["finished"]


def test_the_review_covers_only_what_was_talked_about(app, monkeypatch):
    talk = [*DONE, *says("Your project?"), *DONE, *says("What is bagging?"), *heard("Many trees."), wait_for("has to end now"), CREATED]
    _, _, interview = hold(app, monkeypatch, [*talk, *says("Goodbye!")], do=end_after("Many trees."))
    after = saved(app, interview)
    assert [(line["who"], line["text"]) for line in after["lines"]][3:5] == [("interviewer", "What is bagging?"), ("candidate", "Many trees.")]
    assert len(after["parts"]) == 1 and after["parts"][0]["points"] and after["parts"][0]["question"]


def test_the_feedback_is_heard_to_the_last_word(app, monkeypatch):
    slowly = [VOICE, *says("You explained trees well."), VOICE, *says("Goodbye!"), wait_for("never sent")]     # the line stays open
    got, _, interview = hold(app, monkeypatch, [*TO_THE_END, *slowly])
    assert [line["text"] for line in saved(app, interview)["lines"]][-2:] == ["You explained trees well.", "Goodbye!"]
    assert got.count(b"\x00\x00\x00") == 2


def test_a_forgotten_feedback_is_asked_for(app, monkeypatch):
    monkeypatch.setattr(config, "LIVE_QUESTIONS", 1)
    goodbye = [*says("That was our interview, goodbye!"), wait_for("has to end now")]      # it does not call next_step any more
    talk = [*DONE * 3, *says("Any question for me?"), *heard("What is the job like?"), *goodbye, CREATED, *says("You know trees well.")]
    _, sent, interview = hold(app, monkeypatch, [*talk, wait_for("never sent")])
    assert steps(sent)[-1]["step"] == "their question" and "Give honest feedback" in notes(sent)[-1]
    assert saved(app, interview)["finished"] and saved(app, interview)["lines"][-1]["text"] == "You know trees well."


def test_the_candidate_is_heard_and_can_interrupt(app, monkeypatch):
    events = [wait_for("input_audio_buffer.append"), {"type": "input_audio_buffer.speech_started"}, *TO_THE_END]
    got, sent, _ = hold(app, monkeypatch, events, do=lambda browser: browser.send_bytes(b"\x01\x02" * 2400))
    assert got[0] == {"type": "interrupted"}
    assert any(message["type"] == "input_audio_buffer.append" for message in sent)


def test_when_the_connection_breaks_the_conversation_goes_on_where_it_stopped(app, monkeypatch):
    events = [*DONE, *DONE, *says("What is bagging?"), *heard("Many trees."), ConnectionError("SECRET DETAILS")]
    got, sent, interview = hold(app, monkeypatch, events)
    assert got[-1] == {"type": "problem", "code": "connection_lost"} and not saved(app, interview)["finished"]
    asked = steps(sent)[1]["question"]

    _, sent, _ = hold(app, monkeypatch, [*DONE, *says("Next one."), *TO_THE_END], interview)
    assert "candidate: Many trees." in notes(sent)[0] and "Do not greet again" in notes(sent)[0]
    assert steps(sent)[0]["step"] == "a question" and asked not in [step.get("question") for step in steps(sent)]
    assert saved(app, interview)["finished"]


def test_the_candidate_can_ask_for_the_end(app, monkeypatch):
    _, sent, _ = hold(app, monkeypatch, [wait_for("has to end now"), CREATED, *says("It went well. Goodbye!")],
                      do=lambda browser: browser.send_text("wrap_up"))
    assert notes(sent)[1].startswith("(The interview has to end now.")


def test_after_the_end_was_asked_for_no_question_comes(app, monkeypatch):
    talk = [*DONE, *says("Your project?"), wait_for("has to end now"), *DONE, CREATED, *says("Goodbye!")]     # it asks for one more step
    _, sent, _ = hold(app, monkeypatch, talk, do=end_after("Your project?"))
    assert [step["step"] for step in steps(sent)] == ["project", "feedback"]


@pytest.mark.parametrize("setting, value, note", [
    ("SILENCE_SECONDS", 0, "Nobody has said anything"),
    ("LIVE_MINUTES", 0, "has to end now"),
    ("LIVE_WRAP_UP_COST", 0.001, "has to end now"),
])
def test_the_clock(app, monkeypatch, setting, value, note):
    monkeypatch.setattr(config, setting, value)
    cost = {"type": "openrouter.session.cost", "cost_dollars": 0.05}
    _, sent, _ = hold(app, monkeypatch, [cost, wait_for(note), *TO_THE_END])
    assert note in notes(sent)[1]
    assert round(main.budget.spent, 2) == 0.05                   # the real price, not what was set aside


@pytest.mark.parametrize("loudness, asked", [(9000, False), (200, True)])
def test_a_long_answer_is_not_a_silence_but_a_quiet_room_is(app, monkeypatch, loudness, asked):
    monkeypatch.setattr(config, "SILENCE_SECONDS", 0.5)
    monkeypatch.setattr(config, "LIVE_MINUTES", 2.5 / 60)

    def talk(browser):                                           # the model announces nothing: it does so only when it is interrupted
        for _ in range(28):
            browser.send_bytes(loudness.to_bytes(2, "little") * 2400)
            time.sleep(0.1)

    _, sent, _ = hold(app, monkeypatch, [wait_for("has to end now"), *TO_THE_END], do=talk)
    assert any("Nobody has said" in note for note in notes(sent)) == asked


def test_a_finished_interview_is_closed(app, monkeypatch):
    _, _, interview = hold(app, monkeypatch, [*TO_THE_END, *says("Goodbye!")])
    got, sent, _ = hold(app, monkeypatch, TO_THE_END, interview)
    assert got == [{"type": "problem", "code": "already_answered"}] and sent == []


def test_the_spending_cap_refuses_before_the_call(app, monkeypatch):
    monkeypatch.setattr(main, "budget", Budget(cap=1.0))
    got, sent, _ = hold(app, monkeypatch, TO_THE_END)
    assert got == [{"type": "problem", "code": "budget"}] and sent == []


def test_the_log_never_holds_what_was_said(app, monkeypatch, caplog):
    hold(app, monkeypatch, [*heard("MY PRIVATE STORY"), ConnectionError("MY PRIVATE STORY")])
    assert "connection_lost" in caplog.text and "PRIVATE" not in caplog.text
