"""Video 13, tables to checked JSON: 10 tables of the 2025 yearbook, three routes, scored against armstat's own
spreadsheets, plus declared sum checks scored as a detector.

Routes: text = the page's text layer to qwen/qwen4-35b-a3b (strict JSON schema); image = the page image to
google/gemini-3-flash-preview (same schema); docling = Docling's table finder on the born-digital page (local, free).
Paid calls go to the shared cost ledger results/v13_calls.jsonl and stop at --cap (Q88: under $1 for video 13);
a (table, route) already in results/v13_tables.json is skipped.

Run:  ./ma/.venv/Scripts/python.exe llms/05_vision_docs/py_src/v13_tables.py --routes text,image
      ./ma/.venv/Scripts/python.exe llms/05_vision_docs/py_src/v13_tables.py --routes docling     (local, ~5-10 min)
"""
import argparse
import base64
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import cv2
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_docs_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(REPO / "logs" / "v13_tables.log", encoding="utf-8")])
log = logging.getLogger("v13_tables")
logging.getLogger("httpx").setLevel(logging.WARNING)

OUT = L.RESULTS / "v13_tables.json"
LEDGER = L.RESULTS / "v13_calls.jsonl"
MODELS = {"text": "qwen/qwen4-35b-a3b", "image": "google/gemini-3-flash-preview"}
# (pdf, page, spreadsheet, sheet, printed table number, declared sum rules: (total row, part rows) by key row index)
# 10 tables that sit whole on one page (checked: every spreadsheet number of each is on its page). Sum rules were
# read off each table by hand: 5 tables have none (price indices, "of which" rows, activities that do not add up).
TABLES = [
    ("2025_02_population.pdf", 7, "2. Population.xlsx", "Tab.2.1.", "2.1", [(0, [1, 2]), (0, [3, 4, 5])]),
    ("2025_02_population.pdf", 30, "2. Population.xlsx", "Tab 2.22", "2.22",
     [(0, list(range(1, 9))), (9, list(range(10, 18)))]),
    ("2025_03_labour_market.pdf", 15, "3. Labour Market.xlsx", "Tab.3.8.", "3.8", []),
    ("2025_03_labour_market.pdf", 30, "3. Labour Market.xlsx", "Tab.3.20", "3.20",
     [(0, [1, 2]), (0, [3, 4]), (5, [6, 7]), (5, [8, 9])]),
    ("2025_03_labour_market.pdf", 43, "3. Labour Market.xlsx", "Tab.3.36", "3.36",
     [(0, [1, 2, 3], [0, 1]), (5, [6, 7, 8], [0, 1]), (10, [11, 12, 13], [0, 1])]),
    ("2025_13_agriculture.pdf", 5, "13. Agriculture.xlsx", "Tab.13.2.", "13.2",
     [(0, [1, 2]), (0, [3, 6]), (3, [4, 5]), (6, [7, 8])]),
    ("2025_13_agriculture.pdf", 14, "13. Agriculture.xlsx", "Tab.13.10", "13.10", [(2, [3, 4, 5])]),
    ("2025_13_agriculture.pdf", 17, "13. Agriculture.xlsx", "Tab.13.14", "13.14", []),
    ("2025_18_prices_tariffs.pdf", 11, "18. Prices and Tariffs.xlsx", "Tab.18.2", "18.2", []),
    ("2025_18_prices_tariffs.pdf", 22, "18. Prices and Tariffs.xlsx", "Tab.18.9", "18.9", []),
]
INSTRUCTION = ("This page of the Statistical Yearbook of Armenia 2025 holds table {n}. Return that table: its title, "
               "its unit, the column headers as printed (for example the years), and one row per printed row with "
               "the Armenian part of the row label and the row's numbers in column order. Use null for a dash or an "
               "empty cell. Copy every number exactly as printed; do not compute anything.")


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(x)["cost"] for x in LEDGER.read_text(encoding="utf-8").splitlines() if x.strip())


def check_page(pdf: str, page: int, key: list) -> None:
    """Fail loudly if the chosen page does not hold the table: 90% of the key's numbers must be on it."""
    text = L.page_text(L.ARMSTAT / pdf, page)
    tokens = {float(t.replace(",", ".")) for t in re.findall(r"\d+(?:[.,]\d+)?", text)}
    tokens |= {float(re.sub(r"[  ]", "", t).replace(",", "."))  # "1 091 601" printed with thousands spaces
               for t in re.findall(r"\d{1,3}(?:[  ]\d{3})+(?:[.,]\d+)?", text)}
    want = [v for r in key for v in r["values"] if v is not None]
    share = sum(any(abs(v - t) <= 0.051 for t in tokens) for v in want) / max(len(want), 1)
    if share < 0.9:
        raise RuntimeError(f"{pdf} p{page}: only {share:.0%} of the table's numbers are on the page")


def llm_route(client, route: str, pdf: str, page: int, n: str) -> dict:
    text = INSTRUCTION.format(n=n)
    if route == "text":
        content = [{"type": "text", "text": text + "\n\nThe page's text layer:\n\n" + L.page_text(L.ARMSTAT / pdf, page)}]
    else:
        ok, buf = cv2.imencode(".jpg", L.render(L.ARMSTAT / pdf, page, 200), [cv2.IMWRITE_JPEG_QUALITY, 92])
        url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        content = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODELS[route], messages=[{"role": "user", "content": content}], temperature=0, max_tokens=12000,
        response_format={"type": "json_schema", "json_schema": {"name": "table", "strict": True, "schema": L.TABLE_SCHEMA}},
        extra_body={"reasoning": {"effort": "none"}})
    raw = resp.model_dump()
    usage = raw.get("usage") or {}
    if usage.get("cost") is None:
        raise RuntimeError(f"no cost in the usage: {usage}")
    out = {"model": MODELS[route], "finish_reason": raw["choices"][0]["finish_reason"], "cost": usage["cost"],
           "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
           "seconds": round(time.perf_counter() - t0, 1), "generation_id": raw.get("id")}
    out["table"] = json.loads(raw["choices"][0]["message"]["content"])  # strict schema: must parse
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "v13_tables", "page": f"{pdf}:{page}",
                            "engine": route, **{k: out[k] for k in ("model", "prompt_tokens", "completion_tokens",
                            "cost", "seconds", "finish_reason", "generation_id")}}) + "\n")
    return out


def docling_route(converter, pdf: str, page: int) -> dict:
    t0 = time.perf_counter()
    doc = converter.convert(L.ARMSTAT / pdf, page_range=(page, page)).document
    best = None
    for t in doc.tables:
        df = t.export_to_dataframe(doc=doc)
        rows = []
        for _, r in df.iterrows():
            cells = [str(c) for c in r.tolist()]
            label = next((c for c in cells if re.search(L.SCRIPTS["armenian"], c)), "")
            values = []
            for c in cells:
                c2 = re.sub(r"[  ]", "", c).replace(",", ".")
                if re.fullmatch(r"-?\d+(?:\.\d+)?", c2):
                    values.append(float(c2))
                elif c.strip() in ("-", "–", "…", "..."):
                    values.append(None)
            if values:
                rows.append({"label": label, "values": values})
        if best is None or sum(len(r["values"]) for r in rows) > sum(len(r["values"]) for r in best):
            best = rows
    return {"model": "docling (born-digital page, text layer)", "cost": 0.0,
            "seconds": round(time.perf_counter() - t0, 1), "table": {"rows": best or []}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True, help="comma list of: text, image, docling")
    ap.add_argument("--cap", type=float, default=0.90)
    ap.add_argument("--rescore", action="store_true", help="recompute every score from the saved outputs; no calls")
    args = ap.parse_args()
    routes = args.routes.split(",")
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"instruction": INSTRUCTION, "tables": {}}
    if args.rescore:
        for sheet, entry in results["tables"].items():
            spec = next(t for t in TABLES if t[3] == sheet)
            entry["key"] = L.table_key(spec[2], sheet)
            entry["rules"] = spec[5]
            entry["key_sum_check"] = L.sum_check(entry["key"], spec[5]) if spec[5] else None
            for route, run in entry["routes"].items():
                out_rows = run["table"].get("rows") or []
                run.update(L.score_table(out_rows, entry["key"]))
                if spec[5]:
                    run["sum_check"] = L.sum_check(L.align_rows(out_rows, entry["key"]), spec[5])
                log.info(f"{sheet} {route}: cells {run['cells_right']}/{run['cells_total']}, numbers anywhere "
                         f"{run['numbers_found']}/{run['numbers_total']}, check {run.get('sum_check', {}).get('fires')}")
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    client = converter = None
    if {"text", "image"} & set(routes):
        from openai import OpenAI
        load_dotenv(REPO / ".env")
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit("OPENROUTER_API_KEY missing in .env")
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    if "docling" in routes:
        import torch
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
        torch.set_num_threads(2)
        opts = PdfPipelineOptions()
        opts.do_ocr = False  # born-digital pages: Docling reads the text layer
        opts.do_table_structure = True
        converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    for pdf, page, xlsx, sheet, n, rules in TABLES:
        key = L.table_key(xlsx, sheet)
        check_page(pdf, page, key)
        entry = results["tables"].setdefault(sheet, {"pdf": pdf, "page": page, "number": n, "rules": rules,
                                                     "key": key, "key_sum_check": L.sum_check(key, rules) if rules else None,
                                                     "routes": {}})
        for route in routes:
            if route in entry["routes"]:
                continue
            if route != "docling" and spent() >= args.cap:
                raise SystemExit(f"stopped: ledger ${spent():.4f} reached the cap ${args.cap:.2f}")
            run = docling_route(converter, pdf, page) if route == "docling" else llm_route(client, route, pdf, page, n)
            out_rows = run["table"].get("rows") or []
            run.update(L.score_table(out_rows, key))
            if rules:
                run["sum_check"] = L.sum_check(L.align_rows(out_rows, key), rules)
            entry["routes"][route] = run
            OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            log.info(f"{sheet} {route}: cells {run['cells_right']}/{run['cells_total']}, "
                     f"check {run.get('sum_check', {}).get('fires')}, ${run['cost']:.4f}, {run['seconds']} s "
                     f"| ledger ${spent():.4f}")
    log.info(f"done; ledger ${spent():.4f}")


if __name__ == "__main__":
    main()
