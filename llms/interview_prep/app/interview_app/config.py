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

# the ears and the mouth, the same two models as in the voice lesson
EARS = os.environ.get("EARS", "elevenlabs/scribe-v2")
MOUTH = os.environ.get("MOUTH", "google/gemini-3.8-flash-tts")
VOICE = os.environ.get("VOICE", "Sadaltager")
SOUNDS = Path(os.environ.get("SOUNDS", PROJECT / "sounds"))    # every sentence is made once and kept here
PRICE_PER_SPOKEN_SECOND = 25 * 18 / 1e6     # 25 sound tokens a second, $18 per million: Google's price from 1 January 2027
MAX_RECORDING_BYTES = 6_000_000             # the page stops after 3 minutes, which is far less than this

# the live interview: one speech-to-speech model over one open connection
LIVE_MODEL = os.environ.get("LIVE_MODEL", "google/gemini-live-1")
LIVE_URL = "wss://openrouter.ai/api/alpha/realtime"            # an alpha: it can change without notice
LIVE_QUESTIONS = int(os.environ.get("LIVE_QUESTIONS", "5"))    # each with one to three follow-ups
LIVE_MINUTES = float(os.environ.get("LIVE_MINUTES", "25"))     # then the interviewer wraps up; OpenRouter cuts at 30
LIVE_MAX_COST = float(os.environ.get("LIVE_MAX_COST", "1.50"))  # dollars, set aside for one interview
LIVE_WRAP_UP_COST = 0.8 * LIVE_MAX_COST     # then the interviewer wraps up: the rest pays for the feedback
SILENCE_SECONDS = 25                        # nobody speaks: the interviewer asks whether the candidate needs help
QUIET_BEFORE_FEEDBACK = 2                   # seconds after the candidate's own question was answered
QUIET_AFTER_FEEDBACK = 3                    # seconds after the last word, then our code ends the call
LONGEST_END = 90                            # seconds for the feedback and the goodbye, whatever happens

# the interview question by question
QUESTIONS_PER_INTERVIEW = int(os.environ.get("QUESTIONS_PER_INTERVIEW", "3"))        # each with one follow-up
MAX_ANSWER_CHARS = 3000

# what visitors may use
REQUESTS_PER_MINUTE = int(os.environ.get("REQUESTS_PER_MINUTE", "20"))                # one visitor
DAILY_BUDGET = float(os.environ.get("DAILY_BUDGET", "5.00"))                          # dollars, everybody together
MAX_COST_PER_CALL = float(os.environ.get("MAX_COST_PER_CALL", "0.002"))               # the most one follow-up can cost
MAX_COST_PER_RECORDING = 0.012              # 3 minutes of speech to text
MAX_COST_PER_SENTENCE = 0.015               # half a minute of our voice

# only for the fake model
FAKE_SECONDS = float(os.environ.get("FAKE_SECONDS", "0.5"))
FAKE_COST = float(os.environ.get("FAKE_COST", "0"))
