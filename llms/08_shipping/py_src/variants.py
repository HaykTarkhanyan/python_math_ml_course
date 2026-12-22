"""The template with ONE thing changed at a time, for the measurements of deck 16. Not for students to copy.

  POST /ask_async      the same function as /ask, but declared with `async def`
  GET  /health_def     the same health check, but declared with `def`
  NAIVE_BUDGET=1       the cap looks at what is spent and reserves nothing
  NEW_CONNECTIONS=1    the weather tool opens a new connection for every request, as our first version did
  NO_SCOPE=1           the system prompt without the two lines that say what the demo is for

Started by v16_measure.py, with the app's own environment.
"""
import os

import requests
from fastapi import Request

from agent_app import agent, config, main, tools
from agent_app.limits import Budget, Refused

app = main.app


@app.post("/ask_async")
async def ask_async(question: main.Question, request: Request):
    return main.ask(question, request)


@app.get("/health_def")
def health_def():
    return {"ok": True}


class NaiveBudget(Budget):
    def reserve(self, dollars):
        if self.spent >= self.cap:
            raise Refused(503, "budget", "used up")
        self.reserved += dollars


if os.environ.get("NAIVE_BUDGET"):
    main.budget = NaiveBudget(config.DAILY_BUDGET)

if os.environ.get("NEW_CONNECTIONS"):
    tools.web = requests

if os.environ.get("NO_SCOPE"):
    start = agent.SYSTEM_PROMPT.index("\nYou only help with weather")
    agent.SYSTEM_PROMPT = agent.SYSTEM_PROMPT[:start]
