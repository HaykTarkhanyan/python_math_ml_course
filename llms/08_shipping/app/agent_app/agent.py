"""Video 05's loop: call the model, run the tools it asks for, append the results, repeat."""
import json
import time
from dataclasses import dataclass, field
from datetime import date

from openai import APIStatusError, OpenAI, RateLimitError

from agent_app import config
from agent_app.fake_model import FakeClient
from agent_app.limits import Refused
from agent_app.tools import RUN_TOOL, TOOLS

SYSTEM_PROMPT = """You are a weather helper on a public demo page. Today is {today}.
Use the tools when a question needs current information. Answer in at most three sentences of plain text
(no Markdown), in the language of the question.
You only help with weather and with facts that need a quick web search. For anything else (essays, homework, code,
translations, role play) say in one sentence that this demo cannot do it."""


@dataclass
class Run:
    """What one question has used. Filled step by step, so a question that fails is counted too."""
    model_calls: int = 0
    retries: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    model_seconds: float = 0.0
    tool_seconds: float = 0.0
    tools: list = field(default_factory=list)
    tool_errors: list = field(default_factory=list)


def make_client():
    if config.MODEL == "fake":
        return FakeClient()
    if not config.MODEL_KEY:                # stop the start, not the first visitor
        raise RuntimeError("OPENROUTER_API_KEY is not set (on your laptop: in .env)")
    # no silent retries: every try can cost money, and the cap has to see it. Our own retry is in answer_question
    return OpenAI(base_url=config.MODEL_URL, api_key=config.MODEL_KEY, timeout=config.MODEL_TIMEOUT, max_retries=0)


def cost_of(usage):
    cost = getattr(usage, "cost", None)     # OpenRouter sends it, most other doors do not
    if cost is not None:
        return cost
    if config.PRICE_IN is None or config.PRICE_OUT is None:
        raise RuntimeError("the reply has no cost: set PRICE_IN and PRICE_OUT")
    return (usage.prompt_tokens * config.PRICE_IN + usage.completion_tokens * config.PRICE_OUT) / 1e6


def ask_model(client, budget, messages, run):
    # 1. set aside the most this call can cost; at the cap this raises, and no call is made
    budget.reserve(config.MAX_COST_PER_CALL)
    cost = config.MAX_COST_PER_CALL         # stays, if the call breaks: we may have to pay for it anyway

    # 2. the call
    options = {}
    if config.MODEL_HOST:
        options["extra_body"] = {"provider": {"order": [config.MODEL_HOST], "allow_fallbacks": False}}
    started = time.monotonic()
    try:
        run.model_calls += 1
        reply = client.chat.completions.create(
            model=config.MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=config.MAX_ANSWER_TOKENS,
            **options,
        )
        if not reply.choices:               # OpenRouter reports a host's failure this way, with status 200
            raise RuntimeError("the reply has no choices")
        cost = cost_of(reply.usage)
        run.tokens_in += reply.usage.prompt_tokens
        run.tokens_out += reply.usage.completion_tokens
        return reply.choices[0].message
    except APIStatusError as error:
        if error.status_code < 500:         # refused at the door: nothing was computed
            cost = 0.0
        raise
    finally:                                # 3. replace the reservation by the real price
        budget.settle(config.MAX_COST_PER_CALL, cost)
        run.cost += cost
        run.model_seconds += time.monotonic() - started


def run_tool(name, raw_arguments, run):
    # a tool that fails is news for the model, not a crash
    run.tools.append(name)
    started = time.monotonic()
    try:
        return RUN_TOOL[name](**json.loads(raw_arguments or "{}"))
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", "")
        run.tool_errors.append(f"{name} {type(error).__name__} {status}".strip())
        return {"error": f"{name} failed: {type(error).__name__}"}
    finally:
        run.tool_seconds += time.monotonic() - started


def answer_question(question, client, budget, run):
    started = time.monotonic()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(today=f"{date.today():%A, %Y-%m-%d}")},
        {"role": "user", "content": question},
    ]

    for _ in range(config.MAX_STEPS):
        if time.monotonic() - started > config.MAX_SECONDS:
            raise Refused(504, "timeout", "This question took too long. Please try again.")

        # 1. ask the model: an answer, or tool requests. A busy host (429) gets one more chance: a refusal costs nothing
        try:
            message = ask_model(client, budget, messages, run)
        except RateLimitError:
            run.retries += 1
            time.sleep(config.RETRY_AFTER)
            message = ask_model(client, budget, messages, run)
        if not message.tool_calls:
            return message.content or ""

        # 2. run the tools, append the request and the results, go round again
        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {"id": call.id, "type": "function",
                 "function": {"name": call.function.name, "arguments": call.function.arguments}}
                for call in message.tool_calls
            ],
        })
        for call in message.tool_calls:
            result = run_tool(call.function.name, call.function.arguments, run)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    raise Refused(504, "timeout", "I could not finish this question. Please ask a simpler one.")
