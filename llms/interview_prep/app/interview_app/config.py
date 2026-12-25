"""Every setting of the app. All of them can be changed from outside, through environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT / ".env")               # your laptop. On a host there is no .env: the host sets the variables

HOST = os.environ.get("HOST", "127.0.0.1")  # 127.0.0.1 = only this computer
PORT = int(os.environ.get("PORT", "8000"))

# the database: a Postgres connection string, for example from neon.com
DATABASE_URL = os.environ.get("DATABASE_URL")

# the model that writes the follow-up questions
MODEL = os.environ.get("MODEL", "fake")     # "fake" answers without a key, a network or a bill
MODEL_URL = os.environ.get("MODEL_URL", "https://openrouter.ai/api/v1")
MODEL_KEY = os.environ.get("OPENROUTER_API_KEY")
MODEL_TIMEOUT = float(os.environ.get("MODEL_TIMEOUT", "30"))   # seconds
MAX_FOLLOW_UP_TOKENS = 1500                 # a sentence needs 60; a model that thinks first needs the rest

# the interview
QUESTIONS_PER_INTERVIEW = int(os.environ.get("QUESTIONS_PER_INTERVIEW", "3"))        # each with one follow-up
MAX_ANSWER_CHARS = 3000

# what visitors may use
REQUESTS_PER_MINUTE = int(os.environ.get("REQUESTS_PER_MINUTE", "20"))                # one visitor
DAILY_BUDGET = float(os.environ.get("DAILY_BUDGET", "0.50"))                          # dollars, everybody together
MAX_COST_PER_CALL = float(os.environ.get("MAX_COST_PER_CALL", "0.002"))               # the most one call can cost

# only for the fake model
FAKE_SECONDS = float(os.environ.get("FAKE_SECONDS", "0.5"))
FAKE_COST = float(os.environ.get("FAKE_COST", "0"))
