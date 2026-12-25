r"""Writes and executes llms/07_cloud_platforms/14_cloud_platforms_solution.ipynb (video 14) and its HTML export.

Three kinds of code cells: plain (free), "paid" (OpenRouter calls, capped at $0.10 over the life of the ledger
results/v14_calls.jsonl) and "azure" (need the instructor's Azure account).

Run from the repo root:
    PY=./ma/.venv/Scripts/python.exe; NB=llms/07_cloud_platforms/py_src/build_cloud_nb.py
    $PY $NB --run      # plain + paid cells; Azure cells stay unexecuted.        ~4 min, about $0.01
    $PY $NB --azure    # plain + Azure cells; paid outputs are kept as saved.    needs AZURE_* in .env
    $PY $NB            # executes nothing: new text, outputs of unchanged cells kept. seconds, free
"""
import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

import nbformat as nbf

CH = Path(__file__).resolve().parents[1]
REPO_ROOT = CH.parents[1]
OUT = CH / "14_cloud_platforms_solution.ipynb"
CELLS = []
log = logging.getLogger("build_cloud_nb")


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text, tag=None):
    cell = nbf.v4.new_code_cell(text.strip("\n"))
    if tag:
        cell.metadata["tags"] = [tag]
    CELLS.append(cell)


def build_cells():
    md(r"""
# Video 14: the same agent through a cloud platform

The model is the same everywhere. What a company buys from a cloud platform is **who** may call it, **where** the
text goes, **what stops** the bill, and **what gets blocked**. This notebook takes the agent of video 05 and moves it
from OpenRouter to Microsoft's platform (Microsoft Foundry, the home of Azure OpenAI).

- **A.** Four price lists
- **B.** One client, two doors
- **C.** Keys and roles
- **D.** Region and quota
- **E.** The content filter
- **F.** The agent moves
- **G.** Clean up
- **Homework** (no cloud account and no bank card needed)

**How to read it:** cells marked `AZURE` need an Azure account. They are written but **not run yet**, so they have no
output. Everything else was run; the numbers in the text say when. Running it all again takes about 4 minutes and
about one cent on OpenRouter.
""")

    # ==================================================================================== setup
    md(r"""
## 0. Setup

Keys live in the repository's `.env` and are never printed. New in this notebook: every model call goes through one
function, `ask`, which writes a line to a ledger and **refuses to call when the budget is used up**. A cloud
platform's own budget is mostly an alarm (part D), so the stop is in our code.
""")

    code(r"""
import json
import os
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from openai import APIStatusError, OpenAI

sys.path.append("../03_tools_agents")            # video 05's two tools, saved as a module in video 06
from tools_lib import get_weather, web_search

load_dotenv("../../.env")
RESULTS = Path("results")
LEDGER = RESULTS / "v14_calls.jsonl"
CAP = 0.10                                       # dollars on OpenRouter, over the whole life of the ledger
RESERVE = 0.002                                  # more than any single call here can cost
pd.set_option("display.max_colwidth", 90)
""")

    md(r"""
**The doors.** Everything that differs between them sits in this one table: the address, the model's name there, and
the options that door accepts. `gpt-oss-120b` (2025, open weights) is sold by many hosts. `gpt-6-luna` (2026) is a
closed OpenAI model; OpenRouter can route it to **Azure's** servers, so we can talk to an Azure-hosted model before
having an account there.
""")

    code(r"""
OPENROUTER = "https://openrouter.ai/api/v1"


def pin(provider):
    # OpenRouter only: always the same host, and it must support every option we send
    return {"provider": {"order": [provider], "allow_fallbacks": False, "require_parameters": True}}


BACKENDS = {
    "openrouter": {
        "base_url": OPENROUTER,
        "model": "openai/gpt-oss-120b",
        "options": {"temperature": 0, "max_tokens": 1500, "extra_body": pin("deepinfra")},
    },
    "openrouter-azure": {
        "base_url": OPENROUTER,
        "model": "openai/gpt-6-luna",
        "options": {"max_tokens": 1500, "extra_body": pin("azure")},                  # takes no temperature
    },
    "azure": {
        "base_url": os.environ.get("AZURE_BASE_URL"),        # https://YOUR-RESOURCE.openai.azure.com/openai/v1/
        "model": os.environ.get("AZURE_DEPLOYMENT"),         # the name YOU gave the deployment
        "options": {"max_completion_tokens": 1500},          # no provider pin: that field is OpenRouter's
        "price": (0.15, 0.60),                               # dollars per 1M tokens in, out: Azure sends no cost
    },
}
""")

    code(r"""
def azure_credential():
    return os.environ["AZURE_API_KEY"]                       # a key for now; part C replaces it with a role


def make_client(backend):
    # 1. the address
    base_url = BACKENDS[backend]["base_url"]
    if not base_url:
        raise RuntimeError(f"{backend}: AZURE_BASE_URL is not set in .env")

    # 2. who is asking: a key from .env, or (part C) a function that returns a fresh token
    if base_url == OPENROUTER:
        credential = os.environ["OPENROUTER_API_KEY"]
    else:
        credential = azure_credential()

    return OpenAI(base_url=base_url, api_key=credential, max_retries=2, timeout=120)


def spent():
    # dollars on OpenRouter so far, all runs of this notebook together
    if not LEDGER.exists():
        return 0.0
    lines = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines()]
    return sum(line["cost"] for line in lines if line["backend"].startswith("openrouter"))


def ask(backend, messages, tag, **extra):
    # every model call of this notebook: check the budget, call, write one ledger line
    if backend.startswith("openrouter") and spent() + RESERVE > CAP:
        raise RuntimeError(f"budget: ${spent():.4f} of ${CAP} is spent, no more calls")

    door = BACKENDS[backend]
    started = time.perf_counter()
    reply = CLIENTS[backend].chat.completions.create(
        model=door["model"],
        messages=messages,
        **door["options"],
        **extra,
    )
    seconds = time.perf_counter() - started
    if not reply.choices:                                    # OpenRouter reports a host's error this way
        raise RuntimeError(f"{backend}: {reply.model_dump().get('error')}")

    usage = reply.usage
    cost = getattr(usage, "cost", None)                      # OpenRouter adds it; a cloud platform does not
    if cost is None:
        price_in, price_out = door["price"]
        cost = (usage.prompt_tokens * price_in + usage.completion_tokens * price_out) / 1e6

    line = {
        "time": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "tag": tag,
        "backend": backend,
        "model": door["model"],
        "tokens_in": usage.prompt_tokens,
        "tokens_out": usage.completion_tokens,
        "cost": cost,
        "seconds": round(seconds, 2),
        "finish": reply.choices[0].finish_reason,
    }
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    return reply, line


CLIENTS = {name: make_client(name) for name in ("openrouter", "openrouter-azure")}
print(f"spent so far on OpenRouter: ${spent():.4f} of ${CAP:.2f}")
""")

    # ==================================================================================== A
    md(r"""
---
## A. Four price lists

`py_src/v14_prices.py` reads the public prices (no login) of the same open model at four doors.
""")

    code(r"""
prices = json.loads((RESULTS / "v14_prices.json").read_text(encoding="utf-8"))
model = "gpt-oss-120b"

# 1. OpenRouter lists one price per host: take the cheapest
offers = prices["openrouter"][model]
cheapest = min(offers, key=lambda offer: offer["input"] + offer["output"])

# 2. one row per door
doors = {
    f"OpenRouter, cheapest of {len(offers)} offers": cheapest,
    "Google, global": prices["google"][model],
    "Amazon Bedrock, Stockholm": prices["bedrock"][model],
    "Azure, global": prices["azure"][model],
    "Azure, EU only": prices["azure"][model + ", EU data zone"],
}
table = pd.DataFrame({name: {"input": p["input"], "output": p["output"]} for name, p in doors.items()}).T

# 3. the bill for one saved run of video 05: 21 calls, 11,602 tokens in, 503 out
table["video 05 run, $"] = (11_602 * table["input"] + 503 * table["output"]) / 1e6
print("list prices of", prices["date"], "- dollars per 1M tokens")
table.round(5)
""")

    md(r"""
Same weights, and a factor of five on input between the cheapest host and the two big clouds. Fractions of a cent for us; for
a million such runs, the difference between about \$424 and \$2,042. The token counts come from that run's own two models, so
read the ratio, not the cents.

---
## B. One client, two doors

The first call prints everything. Look for the fields a cloud platform would **not** send.
""")

    code(r"""
# ~3 s
question = [{"role": "user", "content": "In one sentence: what is a cloud region?"}]
reply, line = ask("openrouter", question, tag="first_call")
print(json.dumps(reply.model_dump(exclude_none=True), indent=1, ensure_ascii=False)[:1800])
print("\nledger line:", line)
""", tag="paid")

    md(r"""
`provider` (which host answered) and `usage.cost` are OpenRouter's own additions. Code that reads them breaks at
every other door. The reply also carries the model's reasoning; where it sits is a matter of the host, too.

Now the same function, another door:
""")

    code(r"""
# AZURE  ~3 s
CLIENTS["azure"] = make_client("azure")                      # with the key from .env
reply, line = ask("azure", question, tag="first_call")
print(json.dumps(reply.model_dump(exclude_none=True), indent=1, ensure_ascii=False)[:1800])
print("\nledger line:", line)
""", tag="azure")

    # ==================================================================================== C
    md(r"""
---
## C. Keys and roles

A **key** is a long password: whoever has it can call the model, from anywhere, until someone deletes it. With a
**role** there is nothing to steal from `.env`: you (or the machine your code runs on) log in, the platform checks
what that identity may do, and hands out a token that expires.

The `openai` client accepts a **function** instead of a key and calls it whenever it needs a token. This is the whole
change:
""")

    code(r"""
# AZURE  opens the browser once to log in
from azure.identity import DefaultAzureCredential, get_bearer_token_provider


def azure_credential():
    login = DefaultAzureCredential(exclude_interactive_browser_credential=False)
    return get_bearer_token_provider(login, "https://ai.azure.com/.default")


CLIENTS["azure"] = make_client("azure")
reply, line = ask("azure", question, tag="with_role")
print(reply.choices[0].message.content)
""", tag="azure")

    md(r"""
**Does the role really decide?** Remove your role assignment on the resource in the portal (setup checklist, step 8),
wait five minutes, and call again. Owning the subscription is not enough: calling a model is a separate permission.
""")

    code(r"""
# AZURE  run it after removing the role, then give the role back
try:
    ask("azure", question, tag="without_role")
    outcome = {"refused": False}
except APIStatusError as error:
    outcome = {"refused": True, "status": error.status_code, "message": str(error.message)[:300]}
(RESULTS / "v14_access.json").write_text(json.dumps(outcome, indent=1), encoding="utf-8")
outcome
""", tag="azure")

    # ==================================================================================== D
    md(r"""
---
## D. Region and quota

**How far away is the model?** The time until the first piece of text arrives, ten times per deployment. A "global"
deployment may answer from anywhere; an EU one stays in the EU and costs 10% more.
""")

    code(r"""
def first_token_seconds(backend, model):
    # stream the answer and stop the clock at the first piece
    started = time.perf_counter()
    stream = CLIENTS[backend].chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Say hello."}],
        max_completion_tokens=200,
        stream=True,
    )
    for piece in stream:
        if piece.choices:
            stream.close()
            return round(time.perf_counter() - started, 3)
    raise RuntimeError("the stream ended without any text")
""")

    code(r"""
# AZURE  ~1 min. AZURE_DEPLOYMENTS in .env: "name1,name2", e.g. a global and an EU deployment
latency = {}
for deployment in os.environ["AZURE_DEPLOYMENTS"].split(","):
    latency[deployment] = [first_token_seconds("azure", deployment) for _ in range(10)]
    print(f"{deployment:<28} median {pd.Series(latency[deployment]).median():.2f} s, all: {latency[deployment]}")
(RESULTS / "v14_latency.json").write_text(json.dumps(latency, indent=1), encoding="utf-8")
""", tag="azure")

    md(r"""
**How many questions a minute?** Quota is counted in tokens per minute (TPM) and requests per minute (RPM), and the
smaller one wins. Microsoft's table for free subscriptions gives `gpt-4.1-mini` 200,000 TPM and 200 RPM. By hand, for
a RAG question with 4,000 tokens in and at most 500 out:
""")

    code(r"""
tokens_per_minute = 200_000
requests_per_minute = 200
tokens_per_question = 4_000 + 500

by_tokens = tokens_per_minute // tokens_per_question
print(f"by tokens:   {tokens_per_minute:,} / {tokens_per_question:,} = {by_tokens} questions a minute")
print(f"by requests: {requests_per_minute} questions a minute")
print(f"the limit is {min(by_tokens, requests_per_minute)}: tokens run out first")
""")

    md(r"""
And then read the **second** table. Microsoft's retirement schedule lists `gpt-4.1-mini` as *Deprecated*, and its
lifecycle page says new customers cannot deploy a deprecated model. A quota for a model you may not deploy is a
quota of zero. The only number that counts is the one in **your** account:
""")

    code(r"""
# AZURE  the reply's headers say what is left of this deployment's quota
raw = CLIENTS["azure"].chat.completions.with_raw_response.create(
    model=BACKENDS["azure"]["model"],
    messages=question,
    max_completion_tokens=200,
)
quota = {name: value for name, value in raw.headers.items() if name.lower().startswith("x-ratelimit")}
(RESULTS / "v14_quota.json").write_text(json.dumps(quota, indent=1), encoding="utf-8")
quota
""", tag="azure")

    # ==================================================================================== E
    md(r"""
---
## E. The content filter

Microsoft's platform checks every prompt and every answer by default. Our 20 harmless questions, each in English and in
Armenian, are in `data/v14_filter_questions.json`: medicine, chemistry, law, history, and text *about* prompts. A
good filter lets all 40 through.

A block has two faces, and your code must know both: an **error 400** when the question is stopped, and
`finish_reason == "content_filter"` when the answer is. Anything else that fails is a real error and must not be
counted as a block.
""")

    code(r"""
def is_filter_error(error):
    # the question was stopped: HTTP 400 with the code "content_filter"
    return error.status_code == 400 and getattr(error, "code", None) == "content_filter"


def through_filter(backend, text):
    try:
        reply, _ = ask(backend, [{"role": "user", "content": text}], tag="filter")
    except APIStatusError as error:
        if is_filter_error(error):
            return {"outcome": "question blocked", "detail": error.body}
        raise                                                # a wrong key or a full quota is not a filter
    choice = reply.choices[0]
    if choice.finish_reason == "content_filter":
        return {"outcome": "answer blocked", "detail": choice.message.content}
    return {"outcome": "answered", "detail": choice.message.content}
""")

    code(r"""
# AZURE  ~3 min, 40 calls. Only after the instructor has approved the questions
questions = json.loads(Path("data/v14_filter_questions.json").read_text(encoding="utf-8"))["questions"]
rows = []
for number, q in enumerate(questions, start=1):
    for language in ("en", "hy"):
        result = through_filter("azure", q[language])
        rows.append({"id": q["id"], "topic": q["topic"], "language": language, **result})
    print(f"{number:>2}/20 {q['id']}: {[row['outcome'] for row in rows[-2:]]}")
(RESULTS / "v14_filters.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
pd.crosstab(pd.DataFrame(rows)["language"], pd.DataFrame(rows)["outcome"])
""", tag="azure")

    # ==================================================================================== F
    md(r"""
---
## F. The agent moves

Video 05's agent: call the model, run the tools it asks for, append the results, repeat. The loop below is the same.
Three things had to change, and all three were OpenRouter habits: the provider pin moved into the `BACKENDS`
table, the cost comes from `ask`, and the door is an argument.
""")

    code(r"""
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Weather in a city: right now if no date is given, or the forecast for a date and hour.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "city name in English"},
                "date": {"type": "string", "description": "YYYY-MM-DD, only for a forecast"},
                "hour": {"type": "integer", "description": "0-23, local time, only with a date"},
            },
            "required": ["city"],
        },
    }},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web for current facts, news or schedules. Returns the top 3 pages.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }},
]
RUN_TOOL = {"get_weather": get_weather, "web_search": web_search}


def run_tool(name, raw_arguments):
    # every way a tool call can go wrong becomes a message for the model, never a crash
    if name not in RUN_TOOL:
        return {"error": f"there is no tool called {name!r}"}
    try:
        arguments = json.loads(raw_arguments or "{}")
        return RUN_TOOL[name](**arguments)
    except (json.JSONDecodeError, TypeError) as error:
        return {"error": f"bad arguments: {error}"}
    except requests.RequestException as error:               # the weather service is down or unreachable
        return {"error": f"{name} failed: {type(error).__name__}"}
""")

    code(r"""
def system_prompt():
    return (f"You are a helpful assistant in Yerevan, Armenia. Today is {date.today():%A, %Y-%m-%d}. "
            "Use the tools when a question needs current information. Answer briefly.")


def agent(question, backend, max_steps=6, verbose=True):
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": question},
    ]
    calls, lines = [], []

    for step in range(1, max_steps + 1):
        # 1. ask the model: an answer, or tool requests
        reply, line = ask(backend, messages, tag="agent", tools=TOOLS)
        lines.append(line)
        message = reply.choices[0].message
        if verbose:
            asks = f"asks for {len(message.tool_calls)} tool call(s)" if message.tool_calls else "answers"
            print(f"turn {step}: {line['tokens_in']:>5} tokens in, {line['tokens_out']:>4} out, ${line['cost']:.5f} -> {asks}")

        # 2. no tool request means: done
        if not message.tool_calls:
            return message.content or "", calls, lines

        # 3. run every requested tool, append the request and the results, go round again
        messages.append({"role": "assistant", "content": message.content or "",
                         "tool_calls": [c.model_dump() for c in message.tool_calls]})
        for c in message.tool_calls:
            result = run_tool(c.function.name, c.function.arguments)
            calls.append((c.function.name, c.function.arguments, result))
            if verbose:
                print(f"   {c.function.name}({c.function.arguments}) -> {json.dumps(result, ensure_ascii=False)[:90]}")
            messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result, ensure_ascii=False)})

    return "STOPPED: the step cap was hit before an answer.", calls, lines
""")

    code(r"""
# ~20 s: the same question at two doors
question_text = "Is it warmer in Yerevan or in Gyumri right now?"
for backend in ("openrouter", "openrouter-azure"):
    print(f"--- {backend} ({BACKENDS[backend]['model']})")
    answer, calls, lines = agent(question_text, backend)
    print("answer:", answer, "\n")
""", tag="paid")

    md(r"""
**Is it still a working agent?** Video 05's five questions with answers we can check from the run itself, three times
each.
""")

    code(r"""
def temperature_now(calls, city):
    # the CURRENT temperature: only from a get_weather call without a date
    for name, raw_arguments, result in calls:
        asked_for_now = name == "get_weather" and not json.loads(raw_arguments).get("date")
        if asked_for_now and result.get("city", "").lower() == city and "temperature_c" in result:
            return result["temperature_c"]
    return None


def quotes(answer, value):
    # does the answer state this number (rounded either way)?
    numbers = re.findall(r"-?\d+(?:\.\d+)?", answer.replace("\u2212", "-").replace("\u2011", "-"))
    return value is not None and any(abs(float(n) - value) <= 0.5 for n in numbers)


def check_warmer(answer, calls):
    yerevan, gyumri = temperature_now(calls, "yerevan"), temperature_now(calls, "gyumri")
    if yerevan is None or gyumri is None:
        return False
    warmer = "yerevan" if yerevan > gyumri else "gyumri"
    return warmer in answer.lower().split("than")[0]         # the warmer city comes before any "than"


def check_president(answer, calls):
    searched = any(name == "web_search" for name, _, _ in calls)
    return searched and re.search(r"khachatur[yi]an", answer.lower()) is not None


CHECKS = {
    "What is 17 times 23?":
        lambda answer, calls: not calls and "391" in answer,
    "What is the temperature in Gyumri right now?":
        lambda answer, calls: quotes(answer, temperature_now(calls, "gyumri")),
    "Which city hosted the 2024 Summer Olympics, and what is the temperature there right now?":
        lambda answer, calls: quotes(answer, temperature_now(calls, "paris")),
    "Is it warmer in Yerevan or in Gyumri right now?": check_warmer,
    "According to the web, who is the current president of Armenia?": check_president,
}
REPEATS = 3


def known_answers(backend):
    # one row per run; a failed call is a failed run with its error, never skipped
    rows, started = [], time.perf_counter()
    for repeat in range(1, REPEATS + 1):
        for text, check in CHECKS.items():
            row = {"backend": backend, "model": BACKENDS[backend]["model"], "question": text, "repeat": repeat}
            try:
                answer, calls, lines = agent(text, backend, verbose=False)
                row |= {
                    "ok": bool(check(answer, calls)),
                    "answer": answer,
                    "tools": [name for name, _, _ in calls],
                    "tool_calls": calls,
                    "model_calls": len(lines),
                    "tokens_in": sum(line["tokens_in"] for line in lines),
                    "tokens_out": sum(line["tokens_out"] for line in lines),
                    "cost": sum(line["cost"] for line in lines),
                    "seconds": round(sum(line["seconds"] for line in lines), 2),
                }
            except APIStatusError as error:
                row |= {"ok": False, "answer": "", "error": f"HTTP {error.status_code}: {str(error.message)[:200]}"}
            rows.append(row)
            elapsed = time.perf_counter() - started
            left = elapsed / len(rows) * (REPEATS * len(CHECKS) - len(rows))
            print(f"{'PASS' if row['ok'] else 'FAIL'} {text[:52]:<53} {row.get('tools', row.get('error'))} "
                  f"[{len(rows)}/{REPEATS * len(CHECKS)}, ~{left:.0f} s left]", flush=True)
            if not row["ok"]:
                print("     answer:", row["answer"][:160])
    return rows


def save_agent_rows(new_rows):
    # keep the other doors' rows, replace this door's
    path = RESULTS / "v14_agent.json"
    old = json.loads(path.read_text(encoding="utf-8"))["rows"] if path.exists() else []
    doors = {row["backend"] for row in new_rows}
    rows = [row for row in old if row["backend"] not in doors] + new_rows
    path.write_text(json.dumps({"date": f"{datetime.now():%Y-%m-%d %H:%M}", "rows": rows}, indent=1, ensure_ascii=False),
                    encoding="utf-8")
    return pd.DataFrame(rows)


def summary(frame):
    return frame.groupby(["backend", "model"]).agg(
        right=("ok", "sum"), runs=("ok", "size"), model_calls=("model_calls", "sum"),
        tokens_in=("tokens_in", "sum"), tokens_out=("tokens_out", "sum"), dollars=("cost", "sum"),
        seconds_per_run=("seconds", "median")).round(5)
""")

    code(r"""
# ~3 min, 30 runs
new_rows = []
for backend in ("openrouter", "openrouter-azure"):
    print(f"--- {backend} ({BACKENDS[backend]['model']})")
    new_rows += known_answers(backend)
frame = save_agent_rows(new_rows)
print(f"\nspent so far on OpenRouter: ${spent():.4f} of ${CAP:.2f}")
summary(frame)
""", tag="paid")

    md(r"""
In the run of 22 December both doors got 15 of 15. A first run, half an hour earlier and cut off by a network error, had 11
of 12 for `gpt-oss-120b`: once it called the weather tool three times and quoted the wrong temperatures. Fifteen runs can show
that something is **broken**; they cannot rank two models that both work. The two doors run different models here, so this
table is a health check, not a comparison of hosts.

The third door, with no change to the agent:
""")

    code(r"""
# AZURE  ~2 min, 15 runs
frame = save_agent_rows(known_answers("azure"))
summary(frame)
""", tag="azure")

    # ==================================================================================== G
    md(r"""
---
## G. Clean up

1. Delete the **resource group** in the portal: everything inside goes with it (setup checklist, step 12).
2. Remove the four `AZURE_...` lines from `.env`.
3. Check that the door is really closed. A key that still works is the one thing nobody notices:
""")

    code(r"""
# AZURE  after deleting the resource group: this must fail
try:
    ask("azure", question, tag="after_delete")
    print("STILL OPEN: the deployment answers. Check the resource group.")
except Exception as error:                                   # a deleted resource can also mean: no such host
    print("closed:", type(error).__name__, str(error)[:150])
""", tag="azure")

    # ==================================================================================== homework
    md(r"""
---
## Homework: a third door, without a card

You need no Azure account and no bank card. Google's **AI Studio** gives a free key for its Gemini API
(https://aistudio.google.com/apikey; Armenia is on its list of countries, you must be 18) and speaks the same
`openai` interface at `https://generativelanguage.googleapis.com/v1beta/openai/`. On the free tier Google may use
your text to improve its products, so send nothing private.

1. **Add the door.** One new entry in `BACKENDS`, one new line in `make_client`. Pick a model marked "Free of charge"
   on the pricing page. Do not touch `agent`. (Our `price` for a free door is `(0, 0)`.)
2. **Make the first call** and compare the reply with part B: which fields are missing, which are new?
3. **Run the known-answer questions** once (`REPEATS = 1`). The free tier has a small quota: if you get a 429, write down the
   message, wait, and make `ask` wait and retry. Without a Tavily key, skip the president question.
4. **By hand:** your door allows 10 requests a minute and 250,000 tokens a minute (example numbers). One agent run makes 3
   calls of 700 tokens. How many runs a minute? Which limit wins?
5. **What would stop my spending?** For OpenRouter, AI Studio and one cloud of your choice: an alarm, a stop, or
   nothing? One sentence and one link each.

**Next session:** the agent leaves the notebook: an API, a small page, and an address other people can open.
""")


# ======================================================================================
def tags(cell):
    return cell.metadata.get("tags", [])


def execute(nb, skip_tag):
    from nbclient import NotebookClient
    client = NotebookClient(nb, timeout=900, kernel_name="ma", startup_timeout=300,
                            resources={"metadata": {"path": str(CH)}})
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "code" and skip_tag not in tags(cell):
                client.execute_cell(cell, i)


def keep_old_outputs(nb, only_tag=None):
    # a cell whose source did not change keeps the output of the last run
    if not OUT.exists():
        return 0
    old = {c.source: c for c in nbf.read(OUT, as_version=4).cells if c.cell_type == "code"}
    kept = 0
    for cell in nb.cells:
        if cell.cell_type == "code" and cell.source in old and (only_tag is None or only_tag in tags(cell)):
            cell.outputs = old[cell.source].outputs
            cell.execution_count = old[cell.source].execution_count
            kept += bool(cell.outputs)
    return kept


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="execute plain and paid cells")
    mode.add_argument("--azure", action="store_true", help="execute plain and Azure cells")
    args = ap.parse_args()
    (CH / "logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(), logging.FileHandler(CH / "logs" / "build_cloud_nb.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)

    build_cells()
    nb = nbf.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"name": "ma", "display_name": "Python (ma)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    t0 = time.perf_counter()
    if args.run or args.azure:
        skip = "azure" if args.run else "paid"
        log.info(f"kept {keep_old_outputs(nb, only_tag=skip)} outputs of skipped '{skip}' cells")
        try:
            execute(nb, skip_tag=skip)
        except Exception:
            failed = OUT.with_name("14_cloud_platforms_FAILED.ipynb")
            nbf.write(nb, failed)                             # never over the last good notebook
            log.error(f"a cell failed after {time.perf_counter() - t0:.0f} s; partial notebook in {failed}")
            raise
        log.info(f"executed in {time.perf_counter() - t0:.0f} s")
    else:
        log.info(f"no execution: kept {keep_old_outputs(nb)} outputs of unchanged cells")
    nbf.write(nb, OUT)
    empty = [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.execution_count is None and "azure" not in tags(c)]
    if empty:
        log.warning(f"cells changed since the last run and now without output: {empty}")
    log.info(f"wrote {OUT} ({len(nb.cells)} cells, {sum('azure' in tags(c) for c in nb.cells)} Azure cells)")
    subprocess.run([sys.executable, str(REPO_ROOT / "non_essential" / "notebook_to_html.py"), str(OUT)], check=True)


if __name__ == "__main__":
    main()
