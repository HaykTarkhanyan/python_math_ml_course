"""Recompute every bake-off score from the saved transcripts after a change to the scoring in vision_docs_lib.py.
No API calls, no OCR: reads and rewrites results/v13_local_ocr.json and results/v13_vision_runs.json. About 2 s.
Run: ./ma/.venv/Scripts/python.exe llms/05_vision_docs/py_src/v13_rescore.py
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_docs_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(REPO / "logs" / "v13_rescore.log", encoding="utf-8")])
log = logging.getLogger("v13_rescore")

keys = {p["id"]: p["key"] for p in json.loads((L.RESULTS / "v13_pages.json").read_text(encoding="utf-8"))["pages"]}
for name, field in (("v13_local_ocr.json", "pages"), ("v13_vision_runs.json", "runs")):
    path = L.RESULTS / name
    data = json.loads(path.read_text(encoding="utf-8"))
    n = 0
    for pid, routes in data[field].items():
        for route, run in routes.items():
            for k in [k for k in run if k.startswith(("cer_", "word_f1_", "numbers_"))]:
                del run[k]
            run.update(L.score(run["text"], keys[pid]))
            n += 1
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"{name}: {n} runs rescored")
