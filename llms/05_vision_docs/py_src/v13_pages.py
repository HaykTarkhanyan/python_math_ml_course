"""Build the 18 bake-off page images for video 13 and their answer keys (no API calls, no OCR).

- 2012 Science, pages 1-3: clean renders; key = the text layer decoded from the old 8-bit font.
- 2025 yearbook, 4 pages (Population p3 prose with one planted misspelling, Population p8 table, and the most
  number-dense page of Agriculture and of Prices) x 3 conditions (clean render, mild and heavy simulated scans);
  key = the page's text layer (its numbers all appear in armstat's spreadsheets: checked 2026-12-11, 3,534 of 3,534).
- Armenian Wikisource, encyclopedia pages 304, 262, 62: real scans; key = the validated transcription (it writes
  out some abbreviations, so its error rates are upper bounds; numbers are exact).

Writes data/bakeoff/<id>.jpg and results/v13_pages.json. Deterministic (seed 509). About 20 s.
Run: ./ma/.venv/Scripts/python.exe llms/05_vision_docs/py_src/v13_pages.py
"""
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_docs_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(REPO / "logs" / "v13_pages.log", encoding="utf-8")])
log = logging.getLogger("v13_pages")

SYLFAEN = Path(r"C:\Windows\Fonts\sylfaen.ttf")  # a font with Armenian letters, for the planted misspelling
PLANT = {"word": "վերաբերյալ", "typo": "վերաբեյրալ"}  # two letters swapped; the key keeps the typo


def densest_page(pdf: Path) -> int:
    with pymupdf.open(pdf) as doc:
        counts = [sum(L.numbers(p.get_text()).values()) for p in doc]
    return 1 + max(range(len(counts)), key=counts.__getitem__)


def planted_pdf(pdf: Path, page_no: int) -> Path:
    """A copy of one page with PLANT['word'] replaced by PLANT['typo'] in the same size and place."""
    out = L.BAKEOFF / "planted_source.pdf"
    with pymupdf.open(pdf) as src:
        doc = pymupdf.open()
        doc.insert_pdf(src, from_page=page_no - 1, to_page=page_no - 1)
    page = doc[0]
    hits = page.search_for(PLANT["word"])
    if len(hits) != 1:
        raise RuntimeError(f"expected the planted word once on the page, found {len(hits)}")
    rect = hits[0]
    size = next(s["size"] for b in page.get_text("dict")["blocks"] for line in b.get("lines", [])
                for s in line["spans"] if PLANT["word"] in s["text"])
    page.add_redact_annot(rect, fill=(1, 1, 1))
    page.apply_redactions()
    page.insert_font(fontname="sylf", fontfile=str(SYLFAEN))
    page.insert_text((rect.x0, rect.y1 - 0.22 * size), PLANT["typo"], fontname="sylf", fontsize=size)
    doc.save(out)
    return out


def main():
    t0 = time.perf_counter()
    L.BAKEOFF.mkdir(parents=True, exist_ok=True)
    entries = []

    def save(entry_id, img, **meta):
        path = L.BAKEOFF / f"{entry_id}.jpg"
        if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"could not write {path}")
        key = meta.pop("key")
        entries.append({"id": entry_id, "image": path.relative_to(L.HERE).as_posix(), "height": img.shape[0],
                        "width": img.shape[1], **meta, "key_letters": L.letter_counts(key),
                        "key_numbers": sum(L.numbers(key).values()), "key": key})
        log.info(f"{entry_id}: {img.shape[1]}x{img.shape[0]}, key {entries[-1]['key_letters']}, "
                 f"{entries[-1]['key_numbers']} numbers")

    # 1. 2012: the broken text layer, decoded, is the key
    pdf12 = L.ARMSTAT / "2012_science.pdf"
    for p in (1, 2, 3):
        save(f"y2012_p{p}", L.render(pdf12, p, 200), source="armstat 2012 Science", page=p, condition="clean",
             key=L.decode_armscii(L.page_text(pdf12, p)))

    # 2. 2025: four pages, three conditions
    pop = L.ARMSTAT / "2025_02_population.pdf"
    agri = L.ARMSTAT / "2025_13_agriculture.pdf"
    prices = L.ARMSTAT / "2025_18_prices_tariffs.pdf"
    planted = planted_pdf(pop, 3)
    pages = [("pop_p3", planted, 1, pop, 3, True), ("pop_p8", pop, 8, pop, 8, False),
             ("agri_p%d" % densest_page(agri), agri, densest_page(agri), agri, densest_page(agri), False),
             ("prices_p%d" % densest_page(prices), prices, densest_page(prices), prices, densest_page(prices), False)]
    for name, pdf, page_no, orig_pdf, orig_page, has_plant in pages:
        key = L.page_text(pdf, page_no)
        if has_plant and PLANT["typo"] not in key:
            raise RuntimeError("the planted typo is not in the page's text layer")
        meta = dict(source=f"armstat 2025 {orig_pdf.stem}", page=orig_page, planted=PLANT if has_plant else None)
        save(f"y2025_{name}_clean", L.render(pdf, page_no, 200), condition="clean", key=key, **meta)
        for level in L.SCAN_LEVELS:
            save(f"y2025_{name}_{level}", L.simulate_scan(pdf, page_no, level), condition=f"simulated {level}",
                 key=key, **meta)

    # 3. Wikisource: real scans, validated transcriptions
    for p in (304, 262, 62):
        img = cv2.imread(str(L.WIKISOURCE / f"encyclopedia_p{p}.jpg"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"cannot read encyclopedia_p{p}.jpg")
        key = L.wikitext_to_text((L.WIKISOURCE / f"encyclopedia_p{p}.wikitext").read_text(encoding="utf-8"))
        save(f"wiki_p{p}", img, source="Armenian Wikisource, Armenia Encyclopedia", page=p, condition="real scan",
             key=key)

    L.RESULTS.mkdir(exist_ok=True)
    out = L.RESULTS / "v13_pages.json"
    out.write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M"), "pages": entries}, ensure_ascii=False,
                              indent=1), encoding="utf-8")
    log.info(f"{len(entries)} page images and keys -> {out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
