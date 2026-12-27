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

# who may come in
LOGIN = os.environ.get("LOGIN", "demo")     # "demo": one button, no password, only on this computer. "google": Sign in with Google
PUBLIC_URL = os.environ.get("PUBLIC_URL") or os.environ.get("RENDER_EXTERNAL_URL") or f"http://127.0.0.1:{PORT}"       # what people type in
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET")
SESSION_SECRET = os.environ.get("SESSION_SECRET", "only for this computer")              # signs the cookie: who has it can be anybody
SESSION_DAYS = 30
CLASS_CODE = os.environ.get("CLASS_CODE", "")                  # asked once, after the first sign-in. Empty: nobody is asked

# the model that writes the follow-up questions, reads job descriptions and checks answers
MODEL = os.environ.get("MODEL", "fake")     # "fake" answers without a key, a network or a bill
MODEL_URL = os.environ.get("MODEL_URL", "https://openrouter.ai/api/v1")
MODEL_KEY = os.environ.get("OPENROUTER_API_KEY")
MODEL_TIMEOUT = float(os.environ.get("MODEL_TIMEOUT", "60"))   # seconds
MAX_FOLLOW_UP_TOKENS = 1500                 # a sentence needs 60; a model that thinks first needs the rest
MAX_CHECK_TOKENS = 4000                     # the check of one question
MAX_JOB_TOKENS = 16_000                     # a whole preparation plan, in two languages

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
LIVE_MINUTES = float(os.environ.get("LIVE_MINUTES", "0"))      # 0: one minute, and three for each question. OpenRouter cuts at 30
LIVE_MAX_COST = float(os.environ.get("LIVE_MAX_COST", "1.00"))  # dollars, the most one call may cost
LIVE_LEAST_MONEY = 0.10                     # with less than this left, a call is not worth starting
LIVE_WRAP_UP = 0.8                          # of the money: then the interviewer wraps up, and the rest pays for the feedback
SILENCE_SECONDS = 25                        # nobody speaks: the interviewer asks whether the candidate needs help
QUIET_BEFORE_FEEDBACK = 2                   # seconds after the candidate's own question was answered
QUIET_AFTER_FEEDBACK = 3                    # seconds after the last word, then our code ends the call
LONGEST_END = 90                            # seconds for the feedback and the goodbye, whatever happens

# what the page offers: kind -> number of questions -> (minutes, dollars), both about right. Live gets more expensive with every minute
KINDS = {
    "live": {2: (7, 0.30), 3: (10, 0.50), 4: (13, 0.70)},
    "voice": {1: (3, 0.02), 3: (8, 0.05), 5: (13, 0.08), 8: (20, 0.12)},
    "typed": {1: (4, 0.003), 3: (12, 0.005), 5: (20, 0.01), 8: (32, 0.015)},
}
MAX_ANSWER_CHARS = 3000
MAX_JOB_CHARS = 8000                        # a job description, and the same again for the company
MAX_JOBS = 10                               # one person

# what it may cost, in dollars
REQUESTS_PER_MINUTE = int(os.environ.get("REQUESTS_PER_MINUTE", "120"))               # one person; opening a page takes five
DAILY_BUDGET = float(os.environ.get("DAILY_BUDGET", "5.00"))                          # everybody together
MONTHLY_ALLOWANCE = float(os.environ.get("MONTHLY_ALLOWANCE", "1.00"))                # one person
MAX_COST = {                                # the most ONE call can cost: set aside before it, corrected after it
    "follow-up": 0.002,
    "check": 0.004,
    "job": 0.02,
    "recording": 0.012,                     # 3 minutes of speech to text
    "sentence": 0.015,                      # half a minute of our voice
}

# only for the fake model
FAKE_SECONDS = float(os.environ.get("FAKE_SECONDS", "0.5"))
FAKE_COST = float(os.environ.get("FAKE_COST", "0"))


def check():
    """What must never go online by mistake stops the start."""
    if LOGIN == "demo":
        if HOST not in ("127.0.0.1", "localhost"):
            raise RuntimeError("LOGIN=demo lets anybody in, so it runs only on 127.0.0.1. Online, set LOGIN=google")
        return
    if LOGIN != "google":
        raise RuntimeError("LOGIN has to be demo or google")
    needed = {"GOOGLE_CLIENT_ID": GOOGLE_CLIENT_ID, "GOOGLE_CLIENT_SECRET": GOOGLE_CLIENT_SECRET, "CLASS_CODE": CLASS_CODE}
    if missing := [name for name, value in needed.items() if not value]:
        raise RuntimeError(f"LOGIN=google needs {', '.join(missing)}")
    if HOST not in ("127.0.0.1", "localhost") and not PUBLIC_URL.startswith("https://"):
        raise RuntimeError("PUBLIC_URL has to be the https address of the app: Google sends people back to it")
    if "SESSION_SECRET" not in os.environ or len(SESSION_SECRET) < 32:
        raise RuntimeError("LOGIN=google needs a SESSION_SECRET of at least 32 random characters")
