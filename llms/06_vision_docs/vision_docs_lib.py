"""Shared helpers for video 13 (vision and documents): page images, answer keys and scoring.

Imported by the notebook 13_vision_docs_solution.ipynb and by the batch scripts in py_src/ (v13_pages.py,
v13_local_ocr.py, v13_vision_runs.py), so the same page and the same key are used everywhere (CONVENTIONS
"Notebooks": a module only when other code must import it too).
"""
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ARMSTAT = DATA / "armstat"
WIKISOURCE = DATA / "wikisource"
BAKEOFF = DATA / "bakeoff"
RESULTS = HERE / "results"
SEED = 509

# ---------------------------------------------------------------- the old 8-bit Armenian font (ArmSCII-8)
CAPS = "ԱԲԳԴԵԶԷԸԹԺԻԼԽԾԿՀՁՂՃՄՅՆՇՈՉՊՋՌՍՎՏՐՑՒՓՔՕՖ"
SMALL = "աբգդեզէըթժիլխծկհձղճմյնշոչպջռսվտրցւփքօֆ"
ARMSCII = {0xA2: "և", 0xA3: "։", 0xA4: ")", 0xA5: "(", 0xA6: "»", 0xA7: "«", 0xA8: "—", 0xA9: ".", 0xAA: "՝",
           0xAB: ",", 0xAC: "-", 0xAD: "֊", 0xAE: "…", 0xAF: "՜", 0xB0: "՛", 0xB1: "՞", 0xFE: "՚"}
for _i in range(38):
    ARMSCII[0xB2 + 2 * _i] = CAPS[_i]
    ARMSCII[0xB3 + 2 * _i] = SMALL[_i]
# The 2012 PDFs' font maps byte 0xB5 (բ) to Greek mu U+03BC instead of the Latin-1 micro sign: one extra entry.
ARMSCII[0x03BC] = "բ"


def decode_armscii(text: str) -> str:
    """Map an old-font text layer back to Unicode Armenian. Only words that carry old-font characters are touched,
    so the Russian and English columns of the same page stay as they are."""
    def fix(word: str) -> str:
        if not any(0xA2 <= ord(ch) <= 0xFE or ord(ch) == 0x03BC for ch in word):
            return word
        return "".join(ARMSCII.get(ord(ch), ch) for ch in word)
    return re.sub(r"\S+", lambda m: fix(m.group(0)), text)


# ---------------------------------------------------------------- scripts, words and numbers
SCRIPTS = {"armenian": r"[Ա-֏]", "cyrillic": r"[Ѐ-ӿ]", "latin": r"[A-Za-z]"}


def letter_counts(text: str) -> dict:
    return {name: len(re.findall(pat, text)) for name, pat in SCRIPTS.items()}


def armenian_share(text: str) -> float:
    counts = letter_counts(text)
    total = sum(counts.values())
    return counts["armenian"] / total if total else 0.0


def script_words(text: str, script: str) -> list[str]:
    """The words written in one script, in order. Each column of a trilingual page is one script, so this also
    undoes most reading-order differences between a transcript and the key."""
    pat = re.compile(SCRIPTS[script])
    words = re.findall(r"[^\W\d_]+", text)
    return [w.lower() for w in words if pat.search(w)]


def numbers(text: str) -> Counter:
    """Numbers as printed, normalised: "1 282.3", "1282,3" and "1282.3" all become "1282.3". Digit groups are
    joined only when a decimal part follows, so a table row printed as "100 100 100" stays three numbers."""
    text = re.sub(r"(?<![\d.,])(\d{1,3})((?:[   ]\d{3})+)(?=[.,]\d)",
                  lambda m: m.group(1) + re.sub(r"\D", "", m.group(2)), text)
    found = re.findall(r"\d+(?:[.,]\d+)?", text)
    return Counter(n.replace(",", ".") for n in found)


def dehyphenate(text: str) -> str:
    """Join words split across lines ("կազմակերպութ-\\nյուններ"), in the key and in a transcript alike."""
    return re.sub(r"(\w)[-֊­]\s*\n\s*(\w)", r"\1\2", text)


def score(output: str, key: str) -> dict:
    """Per script: character error rate on that script's words in order (reading order counts), and word overlap F1
    (order-free: what a search index would see). Plus numbers exactly right."""
    result = {}
    output, key = dehyphenate(output), dehyphenate(key)
    for script in SCRIPTS:
        ref_words, hyp_words = script_words(key, script), script_words(output, script)
        ref, hyp = " ".join(ref_words), " ".join(hyp_words)
        if len(ref) >= 50:  # too few letters of this script on the page to score it
            result[f"cer_{script}"] = round(Levenshtein.distance(ref, hyp) / len(ref), 4)
            common = sum((Counter(ref_words) & Counter(hyp_words)).values())
            result[f"word_f1_{script}"] = round(2 * common / (len(ref_words) + len(hyp_words)), 4) if hyp_words else 0.0
    key_numbers, out_numbers = numbers(key), numbers(output)
    right = sum((key_numbers & out_numbers).values())
    result["numbers_total"] = sum(key_numbers.values())
    result["numbers_right"] = right
    result["numbers_invented"] = sum((out_numbers - key_numbers).values())
    return result


# ---------------------------------------------------------------- pages
def page_text(pdf: Path, page_no: int) -> str:
    """The text layer of one page (1-based page number)."""
    with pymupdf.open(pdf) as doc:
        return doc[page_no - 1].get_text()


def render(pdf: Path, page_no: int, dpi: int = 200) -> np.ndarray:
    """One page as a grayscale image."""
    with pymupdf.open(pdf) as doc:
        pix = doc[page_no - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()


SCAN_LEVELS = {  # simulated scans: lower resolution, a slight tilt, blur, noise, JPEG artefacts
    "mild": {"dpi": 150, "angle": 0.8, "blur": 0.6, "noise": 6, "jpeg": 70},
    "heavy": {"dpi": 110, "angle": 1.8, "blur": 1.0, "noise": 14, "jpeg": 45},
}


def simulate_scan(pdf: Path, page_no: int, level: str, seed: int = SEED) -> np.ndarray:
    p = SCAN_LEVELS[level]
    img = render(pdf, page_no, p["dpi"]).astype(np.float32)
    h, w = img.shape
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), p["angle"], 1.0)
    img = cv2.warpAffine(img, rot, (w, h), borderValue=255)
    img = cv2.GaussianBlur(img, (0, 0), p["blur"])
    img += np.random.default_rng(seed).normal(0, p["noise"], img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


# ---------------------------------------------------------------- tables: the spreadsheet key, scoring, sum checks
XLSX = ARMSTAT / "xlsx"  # extracted from 2025_tables_xlsx.7z on first use (not committed)
TOTAL_LABEL = re.compile(r"(?i)ընդամենը|ամբողջ|total|всего")
TABLE_SCHEMA = {  # strict structured output: fixed keys, so a table of any width fits
    "type": "object", "additionalProperties": False, "required": ["title", "unit", "column_headers", "rows"],
    "properties": {
        "title": {"type": "string"}, "unit": {"type": "string"},
        "column_headers": {"type": "array", "items": {"type": "string"}},
        "rows": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["label", "values"],
            "properties": {"label": {"type": "string"},
                           "values": {"type": "array", "items": {"type": ["number", "null"]}}}}}}}


def xlsx_file(section_xlsx: str) -> Path:
    if not XLSX.exists():
        import subprocess
        XLSX.mkdir(parents=True)
        subprocess.run([r"C:\Windows\System32\tar.exe", "-xf", str(ARMSTAT / "2025_tables_xlsx.7z"), "-C", str(XLSX)],
                       check=True)
    hits = list(XLSX.rglob(section_xlsx))
    if len(hits) != 1:
        raise FileNotFoundError(f"{section_xlsx} not found once in {XLSX}")
    return hits[0]


def table_key(section_xlsx: str, sheet: str) -> list[dict]:
    """The rows of one spreadsheet table: the Armenian row label and its numbers (year headers left out)."""
    import openpyxl
    ws = openpyxl.load_workbook(xlsx_file(section_xlsx), data_only=True)[sheet]
    found = []
    for r in ws.iter_rows(values_only=True):
        # Some cells hold numbers as text: Tab.2.5 cell E34 is the string '1\xa0873.9'. Read those as numbers too.
        r = [float(re.sub(r"[  ]", "", c).replace(",", ".")) if isinstance(c, str)
             and re.fullmatch(r"-?\d{1,3}(?:[  ]\d{3})*(?:[.,]\d+)?", c.strip()) else c for c in r]
        nums = {j: c for j, c in enumerate(r) if isinstance(c, (int, float)) and not isinstance(c, bool)}
        label = next((c for c in r if isinstance(c, str) and re.search(SCRIPTS["armenian"], c)), None)
        if label and nums and not all(isinstance(n, int) and 1990 <= n <= 2030 for n in nums.values()):
            found.append((" ".join(label.split()), nums))
    # Keep column positions: an empty cell stays an empty slot, so later numbers do not shift left.
    columns = sorted({j for _, nums in found for j in nums})
    return [{"label": label, "values": [nums.get(j) for j in columns]} for label, nums in found]


def same_number(key_value: float, out_value) -> bool:
    """Equal at the precision the transcript wrote (the sheet may store more decimals than the page prints)."""
    if out_value is None:
        return False
    s = repr(float(out_value))
    decimals = 0 if s.endswith(".0") else len(s.split(".")[1])
    return round(float(key_value), decimals) == float(out_value)


def align_rows(out_rows: list[dict], key_rows: list[dict]) -> list:
    """For each key row, the output row that transcribes it, or None. Walks both tables top to bottom and picks the
    closest label among the next few output rows, because labels repeat ("under 1" in every block)."""
    from rapidfuzz import fuzz

    def norm(s):  # the spreadsheet has stray spaces inside words ("գործունեութ յամբ")
        return re.sub(r"\s+", "", s or "").lower()

    aligned, p = [], 0
    for k in key_rows:
        window = list(range(p, min(p + 4, len(out_rows))))
        if not window:
            aligned.append(None)
            continue
        scores = {i: fuzz.partial_ratio(norm(k["label"]), norm(out_rows[i].get("label"))) for i in window}
        top = max(scores.values())
        # near-ties go to the earliest row: "զբաղվածներ" and "չզբաղվածներ" differ by one letter
        best = min(i for i in window if scores[i] >= top - 3) if top >= 50 else p
        aligned.append(out_rows[best])
        p = best + 1
    return aligned


def score_table(out_rows: list[dict], key_rows: list[dict]) -> dict:
    """Cells exactly right, comparing each key row with its aligned output row position by position."""
    right = total = 0
    wrong_rows = []
    for i, (k, o) in enumerate(zip(key_rows, align_rows(out_rows, key_rows))):
        filled = [j for j, kv in enumerate(k["values"]) if kv is not None]  # a blank (a dash) is not a cell to read
        total += len(filled)
        out_vals = (o or {}).get("values") or []
        ok = sum(same_number(k["values"][j], out_vals[j]) for j in filled if j < len(out_vals))
        right += ok
        if ok < len(filled):
            wrong_rows.append(i)
    # The same numbers ignoring the shape: a model that lays the table out differently (two year blocks side by
    # side) can have every number right and few in the key's place.
    key_vals = Counter(round(float(v), 2) for r in key_rows for v in r["values"] if v is not None)
    out_vals = Counter(round(float(v), 2) for r in out_rows for v in (r.get("values") or []) if v is not None)
    found = sum((key_vals & out_vals).values())
    return {"cells_right": right, "cells_total": total, "rows_with_errors": wrong_rows,
            "numbers_found": found, "numbers_total": sum(key_vals.values())}


def sum_check(rows: list, rules: list, tol_per_part: float = 0.051) -> dict:
    """Declared rules (total row index, part row indices[, columns]): does each total equal the sum of its parts,
    column by column, within rounding? `rows` are aligned to the key, so the same indices work for every transcript.
    The optional column list limits a rule to the columns that add up (not a percentage column)."""
    failing = []
    for rule in rules:
        total_i, parts = rule[0], rule[1]
        columns = rule[2] if len(rule) > 2 else None
        total = rows[total_i]
        for j, tv in enumerate((total or {}).get("values") or []):
            if columns is not None and j not in columns:
                continue
            # a blank part (printed as a dash, e.g. "not stated" by urban and rural) counts as zero
            col = [(rows[i]["values"][j] or 0) if rows[i] and len(rows[i].get("values") or []) > j else 0
                   for i in parts]
            if tv is None:
                failing.append([total_i, j, "missing"])
            elif abs(sum(col) - tv) > tol_per_part * len(parts):
                failing.append([total_i, j, round(sum(col) - tv, 3)])
    return {"rules": len(rules), "failing": failing, "fires": bool(failing)}


# ---------------------------------------------------------------- Wikisource keys
def wikitext_to_text(wikitext: str) -> str:
    """Plain text from a Wikisource page: drop the header and footer, tags, templates and table markup."""
    t = re.sub(r"<noinclude>.*?</noinclude>", " ", wikitext, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"'{2,}", "", t)  # ''italic'' and '''bold''' markup
    t = re.sub(r"\{\{[^{}|]*\|([^{}]*)\}\}", r"\1", t)  # {{center|text}} -> text
    t = re.sub(r"\{\{[^{}]*\}\}", " ", t)
    lines = []
    for line in t.splitlines():
        s = line.strip()
        if s.startswith(("{|", "|}", "|-")):
            continue
        if s.startswith(("|", "!")):
            cells = re.split(r"\|\||!!", s.lstrip("|!"))
            cells = [c.split("|", 1)[1] if re.match(r"\s*\w+=", c) and "|" in c else c for c in cells]
            s = "  ".join(c.strip() for c in cells)
        lines.append(s)
    return re.sub(r"[ \t]+", " ", "\n".join(lines)).strip()
