"""A cost ledger: one JSON line per model call in logs/calls.jsonl, so 'what did this cost?' is answered from data."""
import json
import time

from news_search import config


def record_call(model, usage, label):
    config.LOGS_DIR.mkdir(exist_ok=True)
    entry = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "model": model,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cost": usage.cost,
    }
    with open(config.LEDGER_PATH, "a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")
    return entry


def read_ledger():
    if not config.LEDGER_PATH.exists():
        return []
    with open(config.LEDGER_PATH, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
