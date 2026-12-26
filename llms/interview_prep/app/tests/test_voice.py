"""The spoken interview: the interviewer's voice, and what the ears write down."""
import pytest

from conftest import answer, answers, model_timeout, saved, start
from interview_app import config, main
from interview_app.limits import Budget


def sound(app, interview, position=1):
    return app.get(f"/interviews/{interview['id']}/turns/{position}/sound")


def record(app, interview, recording=b"some sound", kind="audio/webm;codecs=opus"):
    return app.post(f"/interviews/{interview['id']}/recordings", content=recording, headers={"Content-Type": kind})


def test_the_voice_reads_the_question_and_makes_it_only_once(app, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SOUNDS", tmp_path)
    interview = start(app)
    first, second = sound(app, interview), sound(app, interview)
    assert first.headers["content-type"] == "audio/wav" and first.content[:4] == b"RIFF"
    assert second.content == first.content
    assert [request["input"] for request in main.client.requests] == [interview["turn"]["asked"]]


def test_the_voice_says_only_what_the_interview_asked(app):
    assert sound(app, start(app), position=2).status_code == 404


@pytest.mark.parametrize("kind, name", [
    ("audio/webm;codecs=opus", "answer.webm"),                   # Chrome, Edge
    ("audio/ogg; codecs=opus", "answer.ogg"),                    # Firefox
    ("audio/mp4", "answer.mp4"),                                 # Safari
])
def test_a_recording_becomes_text_in_the_language_of_the_interview(app, kind, name):
    interview = start(app, language="hy")
    assert record(app, interview, kind=kind).json() == {"text": "A forest averages many trees."}
    request = main.client.requests[0]
    assert (request["language"], request["file"]) == ("hy", (name, b"some sound", kind))


def test_a_recording_is_not_an_answer_yet(app):
    interview = start(app)
    record(app, interview)
    assert answers(app, interview) == [None]


@pytest.mark.parametrize("heard", ["", "[pause]", " [music] ... "])
def test_silence_is_not_an_answer(app, heard):
    main.client.heard = heard
    refused = record(app, start(app))
    assert (refused.status_code, refused.json()["error"]) == (422, "heard_nothing")


def test_what_the_recognizer_says_about_the_sound_is_left_out(app):
    main.client.heard = "[pause] It averages [cough] trees."
    assert record(app, start(app)).json()["text"] == "It averages trees."


def test_a_recording_that_is_too_long_never_leaves_the_server(app, monkeypatch):
    monkeypatch.setattr(config, "MAX_RECORDING_BYTES", 5)
    assert record(app, start(app)).status_code == 413
    assert main.client.requests == []


def test_after_the_end_nothing_is_written_down_any_more(app):
    interview = start(app)
    for position in range(1, 7):
        answer(app, interview, position)
    assert saved(app, interview)["finished"] and record(app, interview).status_code == 409


def test_the_spending_cap_covers_the_voice(app, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SOUNDS", tmp_path)
    monkeypatch.setattr(main, "budget", Budget(cap=0.001))
    interview = start(app)
    assert sound(app, interview).json()["error"] == record(app, interview).json()["error"] == "budget"
    assert main.client.requests == []


def test_a_call_that_breaks_counts_as_spent():
    budget = Budget(cap=1.0)
    with pytest.raises(Exception), budget.paying(0.01):
        raise model_timeout()
    with budget.paying(0.01) as bill:
        bill.cost = 0.002
    assert (round(budget.spent, 6), round(budget.reserved, 6)) == (0.012, 0)
