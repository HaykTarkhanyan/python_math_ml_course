"""The interviewer, out loud: one question, your answer, a follow-up about what you said, your second answer.

Shown at the end of the voice lesson (video 12), as the start of the class project. It joins two things that exist:
the ears, the mouth and the detector of 05_voice/voice_lib.py, and the interviewer of app/. No database and no page.

Wear headphones. About 1 min and 1 cent. It waits 1.5 s after your last word, not the lesson's 0.5 s: people who think
while they talk stop for longer.

Run:  ./ma/.venv/Scripts/python.exe llms/interview_prep/voice_demo.py [question id] [hy or en]
      question ids: app/interview_app/questions.json
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "05_voice"), str(HERE / "app")]
os.environ.setdefault("MODEL", "openai/gpt-6-luna")
import voice_lib as V  # noqa: E402

V.LEDGER, V.CAP = HERE / "voice_demo_calls.jsonl", 1.00
WAIT_MS = 1500


def say(text, speaker):
    print("interviewer:", text)
    for sentence, pieces in V.speak_ahead(iter([text])):
        for piece in pieces:
            speaker.feed(piece)
    while speaker.busy():
        time.sleep(0.05)


def listen(blocks):
    """The next thing somebody says: from the detector's start to WAIT_MS of silence."""
    import torch
    from silero_vad import VADIterator, load_silero_vad
    ears, said, before = VADIterator(load_silero_vad(), sampling_rate=16000, min_silence_duration_ms=WAIT_MS), None, []
    for block in blocks:
        event = ears(torch.from_numpy(block.astype(np.float32) / 32768)) or {}
        before = [*before[-9:], block]
        if said is not None:
            said.append(block)
        elif "start" in event:
            said = list(before)                              # with the 0.3 s before the detector noticed
        if "end" in event and said:
            return np.concatenate(said)
    raise RuntimeError("the microphone ended before the answer did")


def interview(question_id, language, microphone, speaker):
    """microphone() gives a fresh stream of 32 ms blocks, so nothing the bot says is recorded."""
    from interview_app.interviewer import make_client, write_follow_up
    from interview_app.limits import Budget
    from interview_app.questions import QUESTIONS
    question = QUESTIONS[question_id]
    say(question["question"][language], speaker)
    answer = V.hear(listen(microphone()))
    print("you:", answer)
    started = time.perf_counter()
    follow_up = write_follow_up(question, answer, language, make_client(), Budget(1.0))
    print(f"   (follow-up after {time.perf_counter() - started:.1f} s)")
    say(follow_up, speaker)
    print("you:", V.hear(listen(microphone())))
    print("\nA good answer contains:", *question["points"][language], sep="\n  - ")
    print("Where we learned it:", *(lesson["title"] for lesson in question["lessons"]), sep="\n  - ")


if __name__ == "__main__":
    V.connect()
    talker = V.Speaker()
    question_id = sys.argv[1] if len(sys.argv) > 1 else "overfitting"
    language = sys.argv[2] if len(sys.argv) > 2 else "hy"
    interview(question_id, language, lambda: V.microphone(120), talker)
    talker.finish()
