"""A model that costs nothing: the same interface as the `openai` client, with answers written in advance."""
import time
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

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        time.sleep(self.seconds)
        reply = text_reply("Կարո՞ղ եք օրինակ բերել։ Can you give an example?")
        if self.replies is not None:
            reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, cost=self.cost)
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)], usage=usage)
