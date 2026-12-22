"""A model that costs nothing: the same interface as the `openai` client, with answers written in advance."""
import time
from types import SimpleNamespace

from agent_app import config


def text_reply(text):
    return SimpleNamespace(content=text, tool_calls=None)


def tool_reply(name, arguments, call_id="call_1"):
    call = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
    return SimpleNamespace(content=None, tool_calls=[call])


class FakeClient:
    """Plays back `replies` one by one (an exception is raised). Without replies it always says the same."""

    def __init__(self, replies=None, seconds=None, cost=None):
        self.replies = replies
        self.seconds = config.FAKE_SECONDS if seconds is None else seconds
        self.cost = config.FAKE_COST if cost is None else cost
        self.requests = []                  # what the agent sent
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        time.sleep(self.seconds)
        reply = text_reply("I am a fake model. Set MODEL in .env to ask a real one.")
        if self.replies is not None:
            reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, cost=self.cost)
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)], usage=usage)
