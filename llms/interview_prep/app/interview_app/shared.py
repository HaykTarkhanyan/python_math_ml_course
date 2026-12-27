"""What every request uses. There is one of each, made when the app starts."""
from openai import OpenAI

from interview_app import config
from interview_app.database import Database
from interview_app.fake_model import FakeClient
from interview_app.limits import Budget, RequestLimit


def make_client():
    if config.MODEL == "fake":
        return FakeClient()
    if not config.MODEL_KEY:                # stop the start, not the first visitor
        raise RuntimeError("OPENROUTER_API_KEY is not set (on your laptop: in .env)")
    return OpenAI(base_url=config.MODEL_URL, api_key=config.MODEL_KEY, timeout=config.MODEL_TIMEOUT, max_retries=0)


config.check()
database = Database(config.DATABASE_URL)
client = make_client()
budget = Budget(database, config.DAILY_BUDGET, config.MONTHLY_ALLOWANCE)
request_limit = RequestLimit(config.REQUESTS_PER_MINUTE)
code_limit = RequestLimit(per_minute=5)    # guesses of the class code
