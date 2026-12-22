"""Run the local OCR routes of the video 13 bake-off on the 18 page images: Tesseract with the stock Armenian
model, Tesseract with Calfa's Armenian model, and Docling (layout and tables) with Tesseract inside.

Instructor's machine only (Q71). Needs:
- Tesseract 5 (C:\\Program Files\\Tesseract-OCR, or set TESSERACT_CMD)
- a tessdata folder with hye, rus, eng (github.com/tesseract-ocr/tessdata) and Calfa's hye-calfa-n
  (huggingface.co/calfa-ai/hye-tesseract): ~/.cache/tessdata_v13, or set TESSDATA_V13. Copy the install's
  tessdata/configs and tessdata/tessconfigs folders (and osd.traineddata) into it too: without configs/tsv,
  Tesseract prints plain text where Docling expects TSV, and Docling fails with KeyError: 'text'
- docling in the ma env (DECISIONS #133, Q86)

Runs single file and with few threads (Tesseract 1 thread, torch 2) so the laptop stays usable: about 15-20 min for
18 pages, measured below. Writes results/v13_local_ocr.json (texts, seconds, scores).
Run: ./ma/.venv/Scripts/python.exe llms/05_vision_docs/py_src/v13_local_ocr.py [--limit N]
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # Tesseract
os.environ.setdefault("OMP_NUM_THREADS", "2")    # torch inside Docling
TESSDATA = os.environ.get("TESSDATA_V13", str(Path.home() / ".cache" / "tessdata_v13"))
os.environ["TESSDATA_PREFIX"] = TESSDATA          # Docling checks languages without the tessdata path
TESSERACT = os.environ.get("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_docs_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(REPO / "logs" / "v13_local_ocr.log", encoding="utf-8")])
log = logging.getLogger("v13_local_ocr")


def languages(entry: dict, armenian_model: str) -> list[str]:
    """The scripts actually on the page: the yearbooks are trilingual, the encyclopedia is Armenian."""
    if entry["id"].startswith("wiki_"):
        return [armenian_model, "eng"] if entry["key_letters"]["latin"] else [armenian_model]
    return [armenian_model, "rus", "eng"]


def tesseract(image: Path, langs: list[str]) -> tuple[str, float]:
    t0 = time.perf_counter()
    run = subprocess.run([TESSERACT, str(image), "-", "-l", "+".join(langs), "--tessdata-dir", TESSDATA],
                         capture_output=True, text=True, encoding="utf-8")
    if run.returncode != 0:
        raise RuntimeError(f"tesseract failed on {image.name}: {run.stderr[-500:]}")
    return run.stdout, time.perf_counter() - t0


def docling_converter(langs: list[str], scale: float = 1.0):
    import torch
    import docling.models.stages.ocr.tesseract_ocr_cli_model as tess_cli
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions
    from docling.document_converter import DocumentConverter, ImageFormatOption
    torch.set_num_threads(2)
    # Docling asks Tesseract's orientation detector (OSD) about every text region and rotates by its answer. OSD has
    # no Armenian: on upright Armenian-only pages it answers "180 degrees, script Latin" (measured 2026-12-11 on
    # encyclopedia pages 62 and 304), so Docling turned Armenian columns upside down. All our pages are upright.
    tess_cli._parse_orientation = lambda df_osd: 0
    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.do_table_structure = True
    # scale 1: the images are already 110-200 dpi; Docling's default 3x upscale made a page take ~160 s
    opts.ocr_options = TesseractCliOcrOptions(lang=langs, tesseract_cmd=TESSERACT, path=TESSDATA, scale=scale)
    return DocumentConverter(format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N pages (a test run)")
    args = ap.parse_args()
    pages = json.loads((L.RESULTS / "v13_pages.json").read_text(encoding="utf-8"))["pages"][:args.limit]
    out_path = L.RESULTS / ("v13_local_ocr.json" if args.limit is None else "v13_local_ocr_test.json")
    converters = {}
    results = {}
    t_start = time.perf_counter()
    for i, entry in enumerate(pages, 1):
        image = L.HERE / entry["image"]
        row = {}
        for route, model in (("tesseract_stock", "hye"), ("tesseract_calfa", "hye-calfa-n")):
            text, secs = tesseract(image, languages(entry, model))
            row[route] = {"text": text, "seconds": round(secs, 1), "langs": languages(entry, model),
                          **L.score(text, entry["key"])}
        langs = languages(entry, "hye")
        conv = converters.setdefault("+".join(langs), docling_converter(langs))
        t0 = time.perf_counter()
        doc = conv.convert(image).document
        md = doc.export_to_markdown()
        row["docling"] = {"text": md, "seconds": round(time.perf_counter() - t0, 1), "langs": langs,
                          "tables": [list(t.export_to_dataframe(doc=doc).shape) for t in doc.tables],
                          **L.score(md, entry["key"])}
        results[entry["id"]] = row
        elapsed = time.perf_counter() - t_start
        eta = elapsed / i * (len(pages) - i)
        log.info(f"{i}/{len(pages)} {entry['id']}: " + "; ".join(
            f"{r} {v['seconds']}s numbers {v['numbers_right']}/{v['numbers_total']} cer_hy {v.get('cer_armenian')}"
            for r, v in row.items()) + f" | {elapsed:.0f}s elapsed, ~{eta:.0f}s left")
        out_path.write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M"), "pages": results},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"done: {len(results)} pages in {time.perf_counter() - t_start:.0f} s -> {out_path}")


if __name__ == "__main__":
    main()
