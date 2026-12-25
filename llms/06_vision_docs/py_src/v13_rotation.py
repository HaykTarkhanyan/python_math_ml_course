"""Video 13: what Docling's rotation step does to an Armenian page (deck frame "Tesseract reads upright Armenian as
upside-down Latin").

Docling asks Tesseract's orientation detector about every text region and rotates by its answer. The detector has no
Armenian. This measures the first 2012 page with the rotation on and off, at Docling's default image scale (3x) and at
the 1x that v13_local_ocr.py uses, so the effect of each switch can be told apart. Same scorer throughout; a run already
in results/v13_rotation.json is skipped. Local, no API, ~3 min per run.

Run:  ./ma/.venv/Scripts/python.exe llms/06_vision_docs/py_src/v13_rotation.py
"""
import json
import logging
import time
from collections import Counter

import docling.models.stages.ocr.tesseract_ocr_cli_model as tess_cli

SHIPPED_ORIENTATION = tess_cli._parse_orientation  # before v13_local_ocr replaces it

import v13_local_ocr as O  # noqa: E402
import vision_docs_lib as L  # noqa: E402

log = logging.getLogger("v13_rotation")
PAGE = "y2012_p1"
OUT = L.RESULTS / "v13_rotation.json"
RUNS = [(3.0, True), (3.0, False), (1.0, True), (1.0, False)]


def main():
    pages = json.loads((L.RESULTS / "v13_pages.json").read_text(encoding="utf-8"))["pages"]
    entry = next(p for p in pages if p["id"] == PAGE)
    langs = O.languages(entry, "hye")
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"page": PAGE, "runs": {}}
    for scale, rotate in RUNS:
        name = f"scale {scale:g}, rotation {'on' if rotate else 'off'}"
        if name in out["runs"]:
            continue
        answers = []

        def orientation(df_osd):
            answers.append(SHIPPED_ORIENTATION(df_osd))
            return answers[-1] if rotate else 0

        t0 = time.perf_counter()
        converter = O.docling_converter(langs, scale)  # switches the rotation off; the next line sets it for this run
        tess_cli._parse_orientation = orientation
        text = converter.convert(L.HERE / entry["image"]).document.export_to_markdown()
        out["runs"][name] = {"date": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.perf_counter() - t0, 1),
                             "detector_answers": dict(Counter(str(a) for a in answers)),
                             **L.score(text, entry["key"]), "text": text}
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        r = out["runs"][name]
        log.info(f"RESULT {name}: Armenian error rate {r['cer_armenian']}, Russian {r['cer_cyrillic']}, "
                 f"English {r['cer_latin']}, detector {r['detector_answers']}, {r['seconds']} s")


if __name__ == "__main__":
    main()
