"""Paid calls for the video 13 bake-off: vision models transcribe the page images, and the mistral-ocr engine reads
the same pages, all through OpenRouter (the openai SDK, DECISIONS #110). Run once; the notebook reads the results
and makes only a few live calls of its own, so re-running the notebook does not spend the budget again.

Budget: the instructor's cap is under $1 for all of video 13 (Q88). Every call is appended to the cost ledger
results/v13_calls.jsonl, and the script stops before the ledger total would pass --cap (default $0.90). A pair
(page, engine) already in results/v13_vision_runs.json is skipped, so a crash never pays twice.

Engines (Q87): gemini = google/gemini-3-flash-preview, gpt = openai/gpt-6.1-terra, qwen = qwen/qwen4-35b-a3b,
opus = anthropic/claude-opus-5.5, mistral = OpenRouter's mistral-ocr PDF engine (under qwen, which only says OK).
Needs OPENROUTER_API_KEY in the repository's .env (read with python-dotenv, never printed).

Run:  ./ma/.venv/Scripts/python.exe llms/05_vision_docs/py_src/v13_vision_runs.py --engines gemini --ids y2025_prices_p20_clean
      ./ma/.venv/Scripts/python.exe llms/05_vision_docs/py_src/v13_vision_runs.py --engines qwen,gemini,mistral
About 10-60 s per call; progress and spend are logged after every call.
"""
import argparse
import base64
import json
import logging
import os
import sys
import time
from pathlib import Path

import pymupdf
import requests
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_docs_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(REPO / "logs" / "v13_vision_runs.log", encoding="utf-8")])
log = logging.getLogger("v13_vision_runs")

MODELS = {"gemini": "google/gemini-3-flash-preview", "gpt": "openai/gpt-6.1-terra", "qwen": "qwen/qwen4-35b-a3b",
          "opus": "anthropic/claude-opus-5.5"}
PROMPT = ("Transcribe every word and number on this page exactly as printed, in reading order, column by column. "
          "Keep the original spelling, punctuation and abbreviations, even where they look wrong: do not correct, "
          "translate or summarise. Write tables as Markdown tables. Output only the transcription.")
# Reasoning off for transcription, except where the endpoint refuses: Opus 5.5 on OpenRouter answered
# "Reasoning is mandatory for this endpoint and cannot be disabled" (400, 2026-12-11), so it gets the lowest effort.
REASONING = {"opus": {"effort": "low"}}
LEDGER = L.RESULTS / "v13_calls.jsonl"
OUT = L.RESULTS / "v13_vision_runs.json"
MAX_TOKENS = 12000


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(line)["cost"] for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip())


def data_url(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def page_pdf(image: Path) -> Path:
    """A one-page PDF holding the image, for the PDF engines."""
    out = L.BAKEOFF / "pdf" / (image.stem + ".pdf")
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        doc = pymupdf.open()
        pix = pymupdf.Pixmap(str(image))
        page = doc.new_page(width=pix.width * 72 / 200, height=pix.height * 72 / 200)
        page.insert_image(page.rect, filename=str(image))
        doc.save(out)
    return out


def call(client: OpenAI, engine: str, entry: dict) -> dict:
    image = L.HERE / entry["image"]
    if engine == "mistral":
        content = [{"type": "text", "text": "Reply with OK."},
                   {"type": "file", "file": {"filename": image.stem + ".pdf",
                                             "file_data": data_url(page_pdf(image), "application/pdf")}}]
        extra = {"plugins": [{"id": "file-parser", "pdf": {"engine": "mistral-ocr"}}],
                 "reasoning": {"effort": "none"}}
        model, max_tokens = MODELS["qwen"], 20
    else:
        content = [{"type": "text", "text": PROMPT},
                   {"type": "image_url", "image_url": {"url": data_url(image, "image/jpeg")}}]
        extra = {"reasoning": REASONING.get(engine, {"effort": "none"})}
        model, max_tokens = MODELS[engine], MAX_TOKENS
    t0 = time.perf_counter()
    resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": content}],
                                          temperature=0, max_tokens=max_tokens, extra_body=extra)
    secs = time.perf_counter() - t0
    raw = resp.model_dump()
    msg = raw["choices"][0]["message"]
    usage = raw.get("usage") or {}
    if usage.get("cost") is None:
        raise RuntimeError(f"no cost in the usage of {engine} on {entry['id']}: {usage}")
    if engine == "mistral":
        notes = msg.get("annotations") or []
        parts = [c.get("text", "") for a in notes if a.get("type") == "file"
                 for c in a["file"].get("content", []) if c.get("type") == "text"]
        if not parts:
            raise RuntimeError(f"mistral-ocr returned no parsed text for {entry['id']}")
        text = "\n".join(parts)
    else:
        text = msg.get("content") or ""
    return {"engine": engine, "model": model, "text": text, "finish_reason": raw["choices"][0]["finish_reason"],
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cost": usage["cost"], "seconds": round(secs, 1), "generation_id": raw.get("id"),
            "image_px": [entry["width"], entry["height"]], "reasoning": extra.get("reasoning")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", required=True, help="comma list of: " + ",".join([*MODELS, "mistral"]))
    ap.add_argument("--ids", default=None, help="comma list of page ids (default: all 18)")
    ap.add_argument("--cap", type=float, default=0.90, help="stop before the ledger total passes this many dollars")
    args = ap.parse_args()
    load_dotenv(REPO / ".env")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY missing in .env")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    pages = json.loads((L.RESULTS / "v13_pages.json").read_text(encoding="utf-8"))["pages"]
    if args.ids:
        wanted = args.ids.split(",")
        pages = [p for p in pages if p["id"] in wanted]
        if len(pages) != len(wanted):
            raise SystemExit(f"unknown page id in {wanted}")
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"prompt": PROMPT, "runs": {}}
    todo = [(p, e) for e in args.engines.split(",") for p in pages if e not in results["runs"].get(p["id"], {})]
    log.info(f"{len(todo)} calls to make; ledger so far ${spent():.4f}, cap ${args.cap:.2f}")
    for i, (entry, engine) in enumerate(todo, 1):
        if spent() >= args.cap:
            raise SystemExit(f"stopped: the ledger total ${spent():.4f} reached the cap ${args.cap:.2f}")
        run = call(client, engine, entry)
        run.update(L.score(run["text"], entry["key"]))
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "v13_vision_runs",
                                "page": entry["id"], **{k: run[k] for k in ("engine", "model", "prompt_tokens",
                                "completion_tokens", "cost", "seconds", "finish_reason", "generation_id")}}) + "\n")
        results["runs"].setdefault(entry["id"], {})[engine] = run
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        log.info(f"{i}/{len(todo)} {entry['id']} {engine}: {run['prompt_tokens']} in, {run['completion_tokens']} out, "
                 f"${run['cost']:.4f}, {run['seconds']} s, {run['finish_reason']}; numbers {run['numbers_right']}/"
                 f"{run['numbers_total']}, cer_hy {run.get('cer_armenian')} | ledger ${spent():.4f}")
    log.info(f"done; ledger total ${spent():.4f}")


if __name__ == "__main__":
    main()
