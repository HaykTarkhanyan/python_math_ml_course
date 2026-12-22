# agent-app: an agent behind an address

The agent of video 05 as a small web app: one page, a request limit, a spending cap that refuses, and a log without
anybody's text. Copy this folder, replace the agent, keep the door.

## Start it

You need [uv](https://docs.astral.sh/uv/). From this folder:

```bash
uv sync                          # makes .venv with the pinned versions
uv run python -m agent_app       # then open http://127.0.0.1:8000
uv run pytest                    # 24 tests, no network, no key
```

It starts with a **fake model**: no key, no bill, always the same answer. For a real one:

```bash
cp .env.example .env             # then fill in MODEL, MODEL_HOST and OPENROUTER_API_KEY
```

Create that key with its own credit limit (openrouter.ai, Keys). Our cap can have a bug; the key's limit does not run in
our code.

## What is where

| File | What it does |
|---|---|
| `agent_app/main.py` | the page, `/ask`, `/health`, and what a visitor sees when something fails |
| `agent_app/agent.py` | the loop, with the budget checked before every model call |
| `agent_app/tools.py` | weather, and web search if there is a Tavily key |
| `agent_app/limits.py` | the request limit and the spending cap |
| `agent_app/request_log.py` | one JSON line per question |
| `agent_app/report.py` | `uv run python -m agent_app.report`: how many, how long, how much |
| `agent_app/config.py` | every setting, read from environment variables |
| `agent_app/fake_model.py` | the model that costs nothing |
| `agent_app/index.html` | the page |
| `tests/` | every refusal and every failure, with the fake model |
| `Dockerfile`, `.dockerignore` | the image |

To put your own agent in: change `SYSTEM_PROMPT` in `agent.py` and the functions in `tools.py`. Every model call has to go
through `ask_model`, or the cap does not see it.

## What a visitor can get

| Status | `error` | When |
|---|---|---|
| 200 | | an answer; also when a tool failed and the agent says so |
| 422 | `bad_question` | empty, or more than 500 characters |
| 429 | `too_many` | more than 10 questions in a minute from one address |
| 503 | `busy` | 10 questions are running already, or the model's host is full |
| 503 | `budget` | today's money is used up |
| 503 | `unavailable` | the key is empty (402) or not allowed (403): only you can fix it |
| 504 | `timeout` | the model was too slow, or the agent did not finish in 5 steps |
| 500 | `broken` | everything else, for example a wrong key (401) |

The real reason is in the log line, never in the reply.

## The image

Not built yet on our side: the numbers for size and time are still missing in the deck.

```bash
docker build -t agent-app .
docker image ls agent-app                                  # its size
docker run --rm -p 127.0.0.1:8000:8000 agent-app           # the fake model
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env agent-app
docker run --rm agent-app ls -a /app                       # check: there is no .env in it
```

`--env-file` takes every line as it is: no quotes around the values.

## On a host

1. Set `OPENROUTER_API_KEY`, `MODEL`, `MODEL_HOST` and the limits in the host's settings page. Never in a file.
2. Health check path: `/health`.
3. The host gives the port in `PORT`; the app reads it. With the Dockerfile `HOST` is already `0.0.0.0`; without Docker set it yourself.
4. Run **one** copy. The limits live in the RAM of one process: two copies mean two caps.

Known gaps, on purpose:

- **Visitors behind the host's proxy.** The app may see the proxy's address for everybody. Then "10 a minute" is for all
  visitors together: raise it, or set `FORWARDED_ALLOW_IPS` (a setting of uvicorn) once you know which header your host writes.
  Whoever trusts that header trusts what the visitor typed into it.
- **A free host forgets its files.** After a restart the cap starts at zero. The limit on the key does not.
- **The size of the request is not checked before it is read.** A very large body fills the RAM first and is refused after.
- **No login.** Everybody who has the address can ask.
