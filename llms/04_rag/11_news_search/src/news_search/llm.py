"""Step 8. The one place that calls the chat model, for the answers and for the agent. Every call costs money."""
import os

from dotenv import load_dotenv
from openai import OpenAI

from news_search import config
from news_search.ledger import record_call


def make_client():
    for env_file in config.ENV_FILES:
        if env_file.exists():
            load_dotenv(env_file)   # an earlier file wins: load_dotenv never overrides a key already set
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=3,
        timeout=120,
    )


def call_model(client, messages, tools=None, label="answer"):
    """One model call, pinned to one provider so runs stay comparable. Returns the reply and its cost in dollars."""
    request = {
        "model": config.CHAT_MODEL,
        "messages": messages,
        "max_tokens": config.MAX_ANSWER_TOKENS,
        "extra_body": {
            "provider": {"order": [config.CHAT_PROVIDER], "allow_fallbacks": False},
            "reasoning": {"effort": "low"},
            "usage": {"include": True},
        },
    }
    if tools:
        request["tools"] = tools

    response = client.chat.completions.create(**request)
    if not response.choices:
        raise RuntimeError(f"the provider returned an error: {getattr(response, 'error', None)}")
    if getattr(response.usage, "cost", None) is None:
        raise RuntimeError("OpenRouter returned no cost")
    record_call(config.CHAT_MODEL, response.usage, label)
    return response.choices[0].message, response.usage.cost
