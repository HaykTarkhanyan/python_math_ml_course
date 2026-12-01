"""Paid step: ask real LLMs for the search terms of L42's rambling question (deck 09, "Or just ask a language model").

Replaces a hand-written stand-in that repeated "pressure" and so lost on BM25 for that reason alone (instructor's
review, 2026-12-01). The rules were fixed before the first call: the prompt is the one printed on the slide plus the
question, gpt-4o-mini at temperature 0 is the slide's result, gpt-6.1-terra is a cross-check, one call each, and the
reply is used verbatim.

Writes: results/l42_llm_keywords.json (the record l42_data.py reads) and one line per call to results/l42_calls.jsonl.
Cost: well under $0.01 in total. Time: ~5 s.

Run:  ./ma/.venv/Scripts/python.exe llms/04_rag/py_src/l42_llm_keywords.py
"""

import json
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from l42_data import RAMBLING

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = HERE.parent / "results"
LOGS = REPO / "logs"
LOGS.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(LOGS / "l42_llm_keywords.log", encoding="utf-8")],
)
log = logging.getLogger(__name__)

PROMPT = "Extract the search terms from this question. Return only the terms."
SLIDE_MODEL = "openai/gpt-4o-mini"
MODELS = {
    SLIDE_MODEL: {"temperature": 0},
    "openai/gpt-6.1-terra": {"reasoning": {"effort": "low"}},
}


def main():
    t0 = time.time()
    load_dotenv(REPO / ".env")
    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"], max_retries=3, timeout=120)
    records, total = [], 0.0
    for model, settings in MODELS.items():
        extra = {"provider": {"order": ["openai"], "allow_fallbacks": False, "require_parameters": True},
                 "usage": {"include": True}}
        req = {"model": model, "max_tokens": 1000, "extra_body": extra,
               "messages": [{"role": "user", "content": f"{PROMPT}\n\n{RAMBLING}"}]}
        if "reasoning" in settings:
            extra["reasoning"] = settings["reasoning"]
        if "temperature" in settings:
            req["temperature"] = settings["temperature"]
        resp = client.chat.completions.create(**req)
        if not resp.choices:
            raise RuntimeError(f"{model}: provider error {getattr(resp, 'error', None)}")
        reply = resp.choices[0].message.content
        cost = getattr(resp.usage, "cost", None)
        if not reply or cost is None:
            raise RuntimeError(f"{model}: empty reply or no cost: {reply!r}, {cost!r}")
        total += cost
        log.info("%s  $%.6f  reply %r", model, cost, reply)
        records.append({"model": model, "settings": settings, "reply": reply, "cost": cost,
                        "prompt_tokens": resp.usage.prompt_tokens,
                        "completion_tokens": resp.usage.completion_tokens})
        with open(RESULTS / "l42_calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": "l42_llm_keywords",
                                "model": model, "provider": "openai", "cost": cost,
                                "prompt_tokens": resp.usage.prompt_tokens,
                                "completion_tokens": resp.usage.completion_tokens}) + "\n")
    (RESULTS / "l42_llm_keywords.json").write_text(
        json.dumps({"date": time.strftime("%Y-%m-%d"), "prompt": PROMPT, "question": RAMBLING,
                    "slide_model": SLIDE_MODEL, "records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    log.info("done: $%.6f, %.1f s", total, time.time() - t0)


if __name__ == "__main__":
    main()
