"""One JSON line per question: what it cost and how it ended. Never the question itself, never the visitor's address."""
import json
import logging
import sys
from datetime import datetime, timezone

from agent_app import config
from agent_app.limits import today

log = logging.getLogger("requests_log")


def start_log():
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers.clear()
    log.addHandler(logging.StreamHandler(sys.stdout))                          # a host collects what is printed
    log.addHandler(logging.FileHandler(config.LOG_FILE, encoding="utf-8"))     # a free host loses files on restart


def write_line(status, outcome, seconds, question, run, error=None):
    line = {
        "time": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
        "status": status,
        "outcome": outcome,
        "seconds": round(seconds, 2),
        "model_seconds": round(run.model_seconds, 2),
        "tool_seconds": round(run.tool_seconds, 2),
        "question_chars": len(question),
        "model": config.MODEL,
        "model_calls": run.model_calls,
        "retries": run.retries,
        "tokens_in": run.tokens_in,
        "tokens_out": run.tokens_out,
        "cost": round(run.cost, 7),
        "tools": run.tools,
        "tool_errors": run.tool_errors,
        "error": error,
    }
    log.info(json.dumps(line))


def read_log():
    if not config.LOG_FILE.exists():
        return []
    return [json.loads(line) for line in config.LOG_FILE.read_text(encoding="utf-8").splitlines()]


def spent_today():
    # after a restart the cap must remember what was already spent
    return sum(line["cost"] for line in read_log() if line["time"].startswith(today()))
