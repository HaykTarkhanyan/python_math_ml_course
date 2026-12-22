"""Every setting of the app. All of them can be changed from outside, through environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT / ".env")               # your laptop. On a host there is no .env: the host sets the variables


def optional_number(name):
    return float(os.environ[name]) if os.environ.get(name) else None


# the address. 127.0.0.1 = only this computer; the Dockerfile sets 0.0.0.0 = anybody who can reach the machine
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))

# the model
MODEL = os.environ.get("MODEL", "fake")     # "fake" answers without a key, a network or a bill
MODEL_URL = os.environ.get("MODEL_URL", "https://openrouter.ai/api/v1")
MODEL_HOST = os.environ.get("MODEL_HOST")   # OpenRouter only: one fixed company. Empty = OpenRouter picks a free one
MODEL_KEY = os.environ.get("OPENROUTER_API_KEY")
TAVILY_KEY = os.environ.get("TAVILY_API_KEY")                  # without it the agent has no web search
PRICE_IN = optional_number("PRICE_IN")      # dollars per 1M tokens, only for a door that sends no cost
PRICE_OUT = optional_number("PRICE_OUT")

# how long and how much one question may take
MAX_QUESTION_CHARS = 500
MAX_ANSWER_TOKENS = 1500
MAX_STEPS = 5
MODEL_TIMEOUT = float(os.environ.get("MODEL_TIMEOUT", "30"))   # seconds for one model call
RETRY_AFTER = 2                             # seconds to wait when the model's host is busy
TOOL_TIMEOUT = float(os.environ.get("TOOL_TIMEOUT", "4"))      # seconds for one web request of a tool
MAX_SECONDS = 60                            # no new model call after this many seconds

# what visitors may use
QUESTIONS_PER_MINUTE = int(os.environ.get("QUESTIONS_PER_MINUTE", "10"))              # one visitor
MAX_AT_ONCE = int(os.environ.get("MAX_AT_ONCE", "10"))                                # everybody together
DAILY_BUDGET = float(os.environ.get("DAILY_BUDGET", "0.50"))                          # dollars, everybody together
MAX_COST_PER_CALL = float(os.environ.get("MAX_COST_PER_CALL", "0.002"))               # the most one call can cost

# only for tests and load tests
FAKE_SECONDS = float(os.environ.get("FAKE_SECONDS", "1"))
FAKE_COST = float(os.environ.get("FAKE_COST", "0.0001"))

LOG_FILE = Path(os.environ.get("LOG_DIR", PROJECT / "logs")) / "requests.jsonl"
