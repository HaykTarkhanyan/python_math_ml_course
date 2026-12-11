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


def score(output: str, key: str) -> dict:
    """Character error rate per script (on that script's words, in order) and numbers exactly right."""
    result = {}
    for script in SCRIPTS:
        ref = " ".join(script_words(key, script))
        hyp = " ".join(script_words(output, script))
        if len(ref) >= 50:  # too few letters of this script on the page to score it
            result[f"cer_{script}"] = round(Levenshtein.distance(ref, hyp) / len(ref), 4)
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


# ---------------------------------------------------------------- Wikisource keys
def wikitext_to_text(wikitext: str) -> str:
    """Plain text from a Wikisource page: drop the header and footer, tags, templates and table markup."""
    t = re.sub(r"<noinclude>.*?</noinclude>", " ", wikitext, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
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
