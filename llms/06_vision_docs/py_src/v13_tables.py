"""Video 13, tables to checked JSON: 10 tables of the 2025 yearbook, three routes, scored against armstat's own
spreadsheets, plus declared sum checks scored as a detector.

Routes: text = the page's text layer to qwen/qwen4-35b-a3b (strict JSON schema); image = the page image to
google/gemini-3-flash-preview (same schema); docling = Docling's table finder on the born-digital page (local, free).
Paid calls go to the shared cost ledger results/v13_calls.jsonl and stop at --cap (Q88: under $1 for video 13);
a (table, route) already in results/v13_tables.json is skipped.

Run:  ./ma/.venv/Scripts/python.exe llms/06_vision_docs/py_src/v13_tables.py --routes text,image
      ./ma/.venv/Scripts/python.exe llms/06_vision_docs/py_src/v13_tables.py --docling-raw        (local, ~10 min)
      ./ma/.venv/Scripts/python.exe llms/06_vision_docs/py_src/v13_tables.py --routes docling     (parses the raw cells)
      ./ma/.venv/Scripts/python.exe llms/06_vision_docs/py_src/v13_tables.py --rescore            (no calls)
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
DOCLING_RAW = L.RESULTS / "v13_docling_raw.json"
LEDGER = L.RESULTS / "v13_calls.jsonl"
MODELS = {"text": "qwen/qwen4-35b-a3b", "image": "google/gemini-3-flash-preview"}
# (pdf, page, spreadsheet, sheet, printed table number, declared sum rules: (total row, part rows) by key row index)
# 10 tables that sit whole on one page (checked: every spreadsheet number of each is on its page). Sum rules were
# read off each table by hand: 4 tables have none (price indices, "of which" rows, activities that do not add up).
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


def docling_raw(converter, pdf: str, page: int) -> dict:
    """Every table Docling finds on the page, as raw cell strings, saved to results/v13_docling_raw.json: the parsing
    and the scoring can then change without running Docling again."""
    t0 = time.perf_counter()
    doc = converter.convert(L.ARMSTAT / pdf, page_range=(page, page)).document
    found = []
    for t in doc.tables:
        df = t.export_to_dataframe(doc=doc)
        found.append({"columns": [str(c) for c in df.columns], "rows": [[str(c) for c in r] for r in df.values.tolist()]})
    return {"pdf": pdf, "page": page, "seconds": round(time.perf_counter() - t0, 1), "tables": found}


FOOTNOTE = re.compile("[\ue000-\uf8ff*\u00b7\u00b9\u00b2\u00b3]")  # armstat's footnote marks: "942.0\uf0b2", "1959*"
BLANK = {"-", "–", "…", "..."}


def cell_number(cell: str):
    """The number in one cell, None for a printed dash, "" for an empty cell, the string itself if it is not a number."""
    c = FOOTNOTE.sub("", cell).strip()
    n = re.sub(r"\s", "", c).replace(",", ".")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", n):
        return float(n)
    return None if c in BLANK else c


def docling_rows(raw: dict, key: list) -> list[dict]:
    """Rows of label + values from Docling's raw cells: every table it found on the page, top to bottom (it splits a
    long table at a rule), columns that hold numbers in at least half of their filled cells, positions kept, so a cell
    we cannot read as a number stays an empty slot instead of shifting its row to the left. A page can hold a second
    printed table: only the pieces whose labels are our table's are kept, because the models were told which table to
    return too."""
    from rapidfuzz import fuzz
    pieces = []
    for t in raw["tables"]:
        rows = []
        parsed = [[cell_number(c) for c in r] for r in t["rows"]]
        width = max((len(r) for r in parsed), default=0)
        numeric = []
        for j in range(width):
            filled = [r[j] for r in parsed if j < len(r) and r[j] != ""]
            if filled and sum(isinstance(v, float) or v is None for v in filled) >= len(filled) / 2:
                numeric.append(j)
        for cells, r in zip(t["rows"], parsed):
            values = [r[j] if isinstance(r[j], float) else None for j in numeric]
            printed = [v for v in values if v is not None]
            if printed and not all(v == int(v) and 1990 <= v <= 2030 for v in printed):  # not a row of years
                label = next((c for c in cells if re.search(L.SCRIPTS["armenian"], c)), "")
                rows.append({"label": label, "values": values})
        pieces.append(rows)

    def squeeze(label):
        return re.sub(r"[\s-]+", "", label).lower()

    key_labels = [squeeze(k["label"]) for k in key]
    ours = [rows for rows in pieces if rows and 2 * sum(
        max(fuzz.ratio(squeeze(r["label"]), k) for k in key_labels) >= 80 for r in rows) >= len(rows)]
    return [r for rows in (ours or pieces) for r in rows]


def docling_route(sheet: str, key: list) -> dict:
    raw = json.loads(DOCLING_RAW.read_text(encoding="utf-8"))[sheet]
    return {"model": "docling (born-digital page, text layer)", "cost": 0.0, "seconds": raw["seconds"],
            "pieces": len(raw["tables"]), "table": {"rows": docling_rows(raw, key)}}


def row_check(out_rows: list, key: list) -> dict:
    """Does the transcript have as many rows with numbers as the printed table? The person who declares the sum rules
    counts the rows once; here the count is the key's."""
    got = sum(any(v is not None for v in r.get("values") or []) for r in out_rows)
    return {"expected": len(key), "got": got, "fires": got != len(key)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="", help="comma list of: text, image, docling")
    ap.add_argument("--cap", type=float, default=0.90)
    ap.add_argument("--docling-raw", action="store_true", help="run Docling, save its raw cells, score nothing")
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
                if route == "docling":
                    run["table"] = docling_route(sheet, entry["key"])["table"]
                out_rows = run["table"].get("rows") or []
                run.update(L.score_table(out_rows, entry["key"]))
                run["row_check"] = row_check(out_rows, entry["key"])
                if spec[5]:
                    run["sum_check"] = L.sum_check(L.align_rows(out_rows, entry["key"]), spec[5])
                log.info(f"{sheet} {route}: cells {run['cells_right']}/{run['cells_total']}, numbers anywhere "
                         f"{run['numbers_found']}/{run['numbers_total']}, sum check {run.get('sum_check', {}).get('fires')}, "
                         f"rows {run['row_check']['got']}/{run['row_check']['expected']}")
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    client = converter = None
    if {"text", "image"} & set(routes):
        from openai import OpenAI
        load_dotenv(REPO / ".env")
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit("OPENROUTER_API_KEY missing in .env")
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    if args.docling_raw:
        import torch
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
        torch.set_num_threads(4)
        opts = PdfPipelineOptions()
        opts.do_ocr = False  # born-digital pages: Docling reads the text layer
        opts.do_table_structure = True
        converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        raw = json.loads(DOCLING_RAW.read_text(encoding="utf-8")) if DOCLING_RAW.exists() else {}
        for i, (pdf, page, _, sheet, _, _) in enumerate(TABLES, 1):
            if sheet in raw:
                continue
            raw[sheet] = docling_raw(converter, pdf, page)
            DOCLING_RAW.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
            log.info(f"{i}/{len(TABLES)} {sheet}: {len(raw[sheet]['tables'])} tables on the page, "
                     f"{raw[sheet]['seconds']} s")
        return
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
            run = docling_route(sheet, key) if route == "docling" else llm_route(client, route, pdf, page, n)
            out_rows = run["table"].get("rows") or []
            run.update(L.score_table(out_rows, key))
            run["row_check"] = row_check(out_rows, key)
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
