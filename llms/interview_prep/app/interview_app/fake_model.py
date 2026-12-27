"""Models that cost nothing: the same interface as the `openai` client, with answers written in advance."""
import asyncio
import base64
import io
import json
import time
import wave
from pathlib import Path
from types import SimpleNamespace

from interview_app import config


def text_reply(text):
    return SimpleNamespace(content=text)


class FakeClient:
    """Plays back `replies` one by one (an exception is raised). Without replies it always says the same."""

    def __init__(self, replies=None, seconds=None, cost=None):
        self.replies = replies
        self.seconds = config.FAKE_SECONDS if seconds is None else seconds
        self.cost = config.FAKE_COST if cost is None else cost
        self.requests = []                  # what the interviewer sent
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.audio = SimpleNamespace(
            speech=SimpleNamespace(create=self.speak),
            transcriptions=SimpleNamespace(create=self.hear),
        )
        self.heard = "A forest averages many trees."         # what the fake ears write down

    def speak(self, **request):
        self.requests.append(request)
        file = io.BytesIO()
        with wave.open(file, "wb") as sound:                  # half a second of silence
            sound.setparams((1, 2, 24_000, 0, "NONE", ""))
            sound.writeframes(bytes(24_000))
        return SimpleNamespace(content=file.getvalue())

    def hear(self, **request):
        self.requests.append(request)
        reply = {"text": self.heard, "usage": {"cost": self.cost}}
        return SimpleNamespace(model_dump=lambda: reply)

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        time.sleep(self.seconds)
        reply = text_reply("Կարո՞ղ եք օրինակ բերել։ Can you give an example?")
        if "response_format" in request:
            reply = text_reply(json.dumps(filled_in(request)))
        if self.replies is not None:
            reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, cost=self.cost)
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)], usage=usage)


def filled_in(request):
    """The two forms the app asks for: how good an answer was, and the plan for a job."""
    if request["response_format"]["json_schema"]["name"] == "Check":
        points = json.loads(request["messages"][1]["content"])["points of a good answer"]
        verdicts = ["covered", "partly", "missing"]
        return {"points": [{"verdict": verdicts[i % 3], "quote": ""} for i in range(len(points))],
                "advice": "This is the fake model: the verdicts mean nothing. Set MODEL in .env."}
    plan = json.loads((Path(__file__).parent / "metric_ai_lab.json").read_text(encoding="utf-8"))["plan"]
    questions = [{key: q[key] for key in ("difficulty", "question", "points")} for q in plan["questions"]]
    return {**plan, "company": "A fake company", "questions": questions}


class FakeLiveModel:
    """The live model's side of the connection. It plays back `events`; without them it goes through all steps and says one sentence."""

    def __init__(self, events=None):
        answer = {"type": "conversation.item.input_audio_transcription.completed", "transcript": "(a fake answer)"}
        next_step = {"type": "response.function_call_arguments.done", "name": "next_step", "call_id": "1", "arguments": "{}"}
        silence = base64.b64encode(bytes(24_000)).decode()       # half a second
        self.events = events or [
            *[answer, next_step] * (max(config.KINDS["live"]) + 3),
            {"type": "response.created"},
            {"type": "response.output_audio.delta", "delta": silence},
            {"type": "response.output_audio_transcript.delta", "delta": "I am a fake interviewer. Set MODEL in .env. Goodbye!"},
            {"type": "response.done"},
        ]
        self.sent = []                      # what our code sent to it

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        return False

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def __aiter__(self):
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            if event["type"] == "wait":     # for tests: until our code has sent something of this kind
                while not any(event["for"] in json.dumps(message, ensure_ascii=False) for message in self.sent):
                    await asyncio.sleep(0.01)
                continue
            yield json.dumps(event)
