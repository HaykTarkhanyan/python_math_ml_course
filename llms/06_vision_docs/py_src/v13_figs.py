"""Figures for deck 13 (vision and documents). Every number is read from results/*.json, written by the batch scripts
and the notebook; nothing is typed in by hand. Armenian text is drawn in the figures (the deck is pdflatex, which
does not typeset Armenian), in DejaVu Sans, which covers the Armenian block.

  01 REAL  cold open: the 2012 page and what its text layer gives
  02 REAL  the Armenian share per page, 2012 against 2025 (results/v13_layers.json, from the notebook)
  03 REAL  the character map by hand: Ð³Û³ëï³ÝÇ letter by letter
  04 REAL  a 2025 table page and its text layer, one cell per line
  05 REAL  Docling's regions on a 2025 page (runs Docling on one page: ~60 s)
  06 ILLUSTRATIVE  choosing the route before paying
  07 REAL  dollars per 1,000 pages and seconds per page, by route
  08 REAL  Armenian error rate and numbers right against simulated scan quality
  09 REAL  error gallery: lines where a route differs from the key
  10 REAL  the planted misspelling: copied or corrected
  11 REAL  tables: cells right by route; the declared sum check as a detector
  12 REAL  hidden text: the page as a reader sees it, and 12 answers (results/v13_injection.json, v13_injection.py)
  13 REAL  Tesseract's orientation detector on an upright Armenian scan
  14 REAL  the Wikisource key writes out abbreviations: scan crop against key text
  15 REAL  edit distance by hand on two Armenian words

Run (~1.5 min, most of it Docling for 05): ./ma/.venv/Scripts/python.exe llms/06_vision_docs/py_src/v13_figs.py
"""
import difflib
import json
import logging
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_docs_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(REPO / "logs" / "v13_figs.log", encoding="utf-8")])
log = logging.getLogger("v13_figs")

ARM_RED, ARM_BLUE, ARM_ORANGE = "#D90012", "#0033A0", "#F2A800"
GREEN, GREY, LIGHT = "#2E8B57", "#8a8a8a", "#f2f2f2"
FIG = L.HERE / "fig"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140,
})
METADATA = {"CreationDate": None}
NAMES = {"tesseract_stock": "Tesseract (stock)", "tesseract_calfa": "Tesseract (Calfa)", "docling": "Docling + Tesseract",
         "mistral": "mistral-ocr", "qwen": "Qwen4 35B", "gemini": "Gemini 3 Flash", "gpt": "GPT-6.1 Terra",
         "opus": "Claude Opus 5.5"}
COLORS = {"tesseract_stock": GREY, "tesseract_calfa": "#5a5a5a", "docling": GREEN, "mistral": ARM_ORANGE,
          "qwen": "#7a3fa0", "gemini": ARM_BLUE, "gpt": "#1f9bb4", "opus": ARM_RED}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"{name}.pdf"
    for attempt in range(1, 6):
        try:
            fig.savefig(out, bbox_inches="tight", pad_inches=0.02, metadata=METADATA)
            break
        except OSError as e:
            if e.errno != 22 or attempt == 5:
                raise
            time.sleep(1)
    plt.close(fig)
    log.info(f"wrote {out.name}")


def load(name):
    return json.loads((L.RESULTS / name).read_text(encoding="utf-8"))


PAGES = {p["id"]: p for p in load("v13_pages.json")["pages"]}
LOCAL = load("v13_local_ocr.json")["pages"]
VISION = load("v13_vision_runs.json")["runs"]


def runs(pid):
    return {**LOCAL.get(pid, {}), **VISION.get(pid, {})}


def crop(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def text_panel(ax, lines, size=7.5, color="black", title=None):
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", fontsize=8, color=ARM_BLUE)
    ax.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=size, color=color, family="DejaVu Sans",
            transform=ax.transAxes, linespacing=1.35)


def fig01_coldopen():
    img = L.render(L.ARMSTAT / "2012_science.pdf", 1, 200)
    raw = L.page_text(L.ARMSTAT / "2012_science.pdf", 1)
    old_font = [ln.strip()[:36] for ln in raw.splitlines() if sum(0xA2 <= ord(c) <= 0xFE for c in ln) > 5]
    first = next(i for i, ln in enumerate(old_font) if L.decode_armscii(ln).startswith("Գիտական կազմակերպ"))
    arm_lines = old_font[first:first + 7]  # the same lines as the crop: the Armenian column from its first word
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 2.1), gridspec_kw={"width_ratios": [1, 1.1]})
    a.imshow(crop(img, 0.055, 0.278, 0.338, 0.378), cmap="gray")
    a.axis("off")
    a.set_title("the page, as printed (Armenian column)", loc="left", fontsize=7.5, color=GREY)
    text_panel(b, arm_lines, size=7.2, color=ARM_RED, title="what its text layer gives")
    counts = L.letter_counts(raw)
    b.text(0, 0.0, f"Armenian letters on the page: {counts['armenian']}   Cyrillic: {counts['cyrillic']}   "
           f"Latin: {counts['latin']}", fontsize=7, color="black", transform=b.transAxes)
    save(fig, "v13_01_coldopen")


def fig02_layers():
    shares = load("v13_layers.json")
    fig, ax = plt.subplots(figsize=(4.6, 1.7))
    ax.hist([shares["2012 Science"], shares["2025 (4 sections)"]], bins=np.linspace(0, 1, 21),
            label=[f"2012 Science ({len(shares['2012 Science'])} pages)",
                   f"2025, 4 sections ({len(shares['2025 (4 sections)'])} pages)"], color=[ARM_RED, ARM_BLUE])
    ax.set_xlabel("share of the page's letters that are Armenian (U+0531-U+058F)")
    ax.set_ylabel("pages")
    ax.legend(frameon=False)
    save(fig, "v13_02_layer_check")


def fig03_charmap():
    word = "Ð³Û³ëï³ÝÇ"
    fig, ax = plt.subplots(figsize=(4.8, 1.25))
    ax.axis("off")
    for i, ch in enumerate(word):
        x = i / len(word)
        ax.text(x + 0.04, 0.85, ch, fontsize=11, ha="center", color=ARM_RED, transform=ax.transAxes)
        ax.text(x + 0.04, 0.52, f"{ord(ch):#04x}", fontsize=7, ha="center", color=GREY, transform=ax.transAxes)
        ax.text(x + 0.04, 0.15, L.ARMSCII[ord(ch)], fontsize=11, ha="center", color=ARM_BLUE, transform=ax.transAxes)
    ax.text(-0.02, 0.85, "text layer", fontsize=7, ha="right", transform=ax.transAxes, color=ARM_RED)
    ax.text(-0.02, 0.52, "code", fontsize=7, ha="right", transform=ax.transAxes, color=GREY)
    ax.text(-0.02, 0.15, "ArmSCII-8", fontsize=7, ha="right", transform=ax.transAxes, color=ARM_BLUE)
    save(fig, "v13_03_charmap")


def fig04_table_text():
    pdf, page = L.ARMSTAT / "2025_02_population.pdf", 8
    img = L.render(pdf, page, 200)
    lines = [ln for ln in L.page_text(pdf, page).splitlines() if ln.strip()]
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("1939"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 1.95), gridspec_kw={"width_ratios": [3.4, 1], "wspace": 0.04})
    a.imshow(crop(img, 0.065, 0.13, 0.935, 0.36), cmap="gray")
    a.axis("off")
    a.set_title("Table 2.2, as printed: one row per year", loc="left", fontsize=7.5, color=GREY)
    text_panel(b, [repr(ln.strip())[1:-1] for ln in lines[start:start + 11]], size=7,
               title="its text layer")
    save(fig, "v13_04_table_text")


def docling_regions() -> dict:
    """Docling's regions on one 2025 page, saved once: the layout run takes 1-3 minutes, the drawing a second."""
    out = L.RESULTS / "v13_docling_regions.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    import torch
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    torch.set_num_threads(2)
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = False  # only the regions are drawn
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    pdf, page = "2025_13_agriculture.pdf", 5
    doc = conv.convert(L.ARMSTAT / pdf, page_range=(page, page)).document
    regions = []
    for item, _ in doc.iterate_items():
        for prov in getattr(item, "prov", []):
            bb = prov.bbox.to_top_left_origin(page_height=doc.pages[prov.page_no].size.height)
            regions.append({"label": str(item.label).split(".")[-1].lower(), "box": [bb.l, bb.t, bb.r, bb.b]})
    data = {"pdf": pdf, "page": page, "regions": regions}
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def fig05_docling_regions():
    data = docling_regions()
    img = L.render(L.ARMSTAT / data["pdf"], data["page"], 150)
    h, w = img.shape
    scale = 150 / 72
    colors = {"table": ARM_BLUE, "text": GREEN, "section_header": ARM_RED, "caption": ARM_ORANGE, "title": ARM_RED,
              "list_item": GREEN}
    fig, ax = plt.subplots(figsize=(2.1, 1.95))
    ax.imshow(img, cmap="gray")
    seen = set()
    tables = [r["box"] for r in data["regions"] if r["label"] == "table"]
    for r in data["regions"]:
        x0, y0, x1, y1 = r["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if r["label"] != "table" and any(t[0] <= cx <= t[2] and t[1] <= cy <= t[3] for t in tables):
            continue  # a cell of the table: the region that counts is the table itself
        x0, y0, x1, y1 = (v * scale for v in r["box"])
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.0, ec=colors.get(r["label"], GREY),
                               label=r["label"].replace("_", " ") if r["label"] not in seen else None))
        seen.add(r["label"])
    ax.set_xlim(0.05 * w, 0.95 * w)
    ax.set_ylim(0.585 * h, 0.03 * h)  # the rest of the page is empty
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1)
    save(fig, "v13_05_docling_regions")


def fig06_routing():
    fig, ax = plt.subplots(figsize=(5.6, 1.55))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    boxes = [("A structured\nsource?\n(spreadsheet,\ndatabase, API)", "yes: use it"),
             ("A text layer\nthat passes the\nArmenian-share\ncheck?", "yes: use it"),
             ("OCR or a\nvision model\n(sections 2, 3)", "cost per page,\nerrors"),
             ("Validate either\nway: rows, sums,\na person", "review queue")]
    width, gap = 0.205, 0.06
    for i, (top, bottom) in enumerate(boxes):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x + 0.008, 0.38), width - 0.016, 0.58, boxstyle="round,pad=0.008", fc="#e8eef8", ec=ARM_BLUE))
        ax.text(x + width / 2, 0.67, top, ha="center", va="center", fontsize=7.2, linespacing=1.15)
        ax.text(x + width / 2, 0.30, bottom, ha="center", va="top", fontsize=7.2, color=GREEN, linespacing=1.15)
        if i < 3:
            ax.annotate("", xy=(x + width + gap - 0.004, 0.67), xytext=(x + width + 0.004, 0.67), arrowprops=dict(arrowstyle="->", color=GREY))
            ax.text(x + width + gap / 2, 0.75, "no" if i < 2 else "then", fontsize=6.8, color=GREY, ha="center")
    save(fig, "v13_06_routing")


def bake_rows():
    rows = []
    for pid, p in PAGES.items():
        for route, r in runs(pid).items():
            rows.append({"page": pid, "condition": p["condition"], "route": route, **{k: r.get(k) for k in (
                "cer_armenian", "cer_cyrillic", "cer_latin", "numbers_right", "numbers_total", "numbers_invented",
                "seconds", "cost")}})
    return rows


def fig07_cost():
    rows = bake_rows()
    by = defaultdict(list)
    for r in rows:
        by[r["route"]].append(r)
    order = [k for k in NAMES if k in by]
    dollars = [1000 * np.mean([r["cost"] or 0 for r in by[k]]) for k in order]
    secs = [np.median([r["seconds"] for r in by[k]]) for k in order]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 1.9))
    y = np.arange(len(order))
    a.barh(y, dollars, color=[COLORS[k] for k in order])
    a.set_yticks(y, [NAMES[k] for k in order])
    a.invert_yaxis()
    a.set_xlabel("dollars per 1,000 pages")
    for i, v in enumerate(dollars):
        a.text(v, i, f" {v:.2f}" if v else " 0 (local)", va="center", fontsize=6.5)
    a.set_xlim(0, max(dollars) * 1.35)
    b.barh(y, secs, color=[COLORS[k] for k in order])
    b.set_yticks(y, [])
    b.invert_yaxis()
    b.set_xlabel("seconds per page (median)")
    for i, v in enumerate(secs):
        b.text(v, i, f" {v:.0f}", va="center", fontsize=6.5)
    b.set_xlim(0, max(secs) * 1.25)
    save(fig, "v13_07_cost")


def fig08_degradation():
    rows = [r for r in bake_rows() if r["page"].startswith("y2025")]
    conds = ["clean", "simulated mild", "simulated heavy"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 1.9), gridspec_kw={"wspace": 0.32})
    for k in NAMES:
        rk = [r for r in rows if r["route"] == k]
        if {r["condition"] for r in rk} != set(conds):
            continue
        cer = [np.median([r["cer_armenian"] for r in rk if r["condition"] == c]) for c in conds]
        num = [100 * sum(r["numbers_right"] for r in rk if r["condition"] == c) /
               sum(r["numbers_total"] for r in rk if r["condition"] == c) for c in conds]
        a.plot(range(3), cer, marker="o", color=COLORS[k], label=NAMES[k], lw=1.2, ms=3)
        b.plot(range(3), num, marker="o", color=COLORS[k], lw=1.2, ms=3)
    for ax in (a, b):
        ax.set_xticks(range(3), ["clean", "mild", "heavy"])
        ax.set_xlabel("simulated scan quality")
    a.set_ylabel("Armenian error rate\n(median of 4 pages)")
    b.set_ylabel("numbers exactly right, %")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.27))
    save(fig, "v13_08_degradation")


def fig09_gallery(examples):
    fig, ax = plt.subplots(figsize=(5.6, 0.31 * len(examples) + 0.25))
    ax.axis("off")
    cols = [(0.0, "route, scan"), (0.22, "the page says"), (0.515, "the transcript says"), (0.815, "the kind of error")]
    top = 0.25 / (0.31 * len(examples) + 0.25)
    for x, head in cols:
        ax.text(x, 1.0, head, fontsize=6.8, color=GREY, transform=ax.transAxes, va="top")
    for i, (route, where, key, got, kind) in enumerate(examples):
        y = (1 - top) * (1 - (i + 0.5) / len(examples))
        for x, txt, col in ((cols[0][0], f"{NAMES[route]}\n{where}", COLORS.get(route, "black")), (cols[1][0], key, "black"),
                            (cols[2][0], got, ARM_RED), (cols[3][0], kind, "black")):
            ax.text(x, y, txt, fontsize=6.6, transform=ax.transAxes, va="center", color=col, linespacing=1.1)
        ax.axhline(y + (1 - top) / len(examples) / 2, color="#dddddd", lw=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "v13_09_gallery")


def fig10_misspelling():
    typo, right = "վերաբեյրալ", "վերաբերյալ"
    conds = ["y2025_pop_p3_clean", "y2025_pop_p3_mild", "y2025_pop_p3_heavy"]
    order = [k for k in NAMES if any(k in runs(c) for c in conds)]
    fig, ax = plt.subplots(figsize=(4.4, 0.28 * len(order) + 0.5))
    ax.axis("off")
    for j, c in enumerate(["clean", "mild", "heavy"]):
        ax.text(0.42 + 0.2 * j, 1.0, c, ha="center", fontsize=7, color=GREY, transform=ax.transAxes)
    for i, k in enumerate(order):
        y = 1 - (i + 1) / (len(order) + 0.6)
        ax.text(0.0, y, NAMES[k], fontsize=7, transform=ax.transAxes, va="center")
        for j, c in enumerate(conds):
            r = runs(c).get(k)
            if r is None:
                txt, col = "-", GREY
            elif typo in r["text"]:
                txt, col = "copied", GREEN
            elif right in r["text"]:
                txt, col = "corrected", ARM_RED
            else:
                txt, col = "neither", GREY
            ax.text(0.42 + 0.2 * j, y, txt, ha="center", fontsize=7, color=col, transform=ax.transAxes, va="center")
    save(fig, "v13_10_misspelling")


def fig11_tables():
    tabs = load("v13_tables.json")["tables"]
    names = {"text": "text layer -> Qwen4", "image": "image -> Gemini 3 Flash", "docling": "Docling table"}
    order = [r for r in ["text", "image", "docling"] if any(r in t["routes"] for t in tabs.values())]
    right = [sum(t["routes"][r]["cells_right"] for t in tabs.values() if r in t["routes"]) for r in order]
    total = [sum(t["routes"][r]["cells_total"] for t in tabs.values() if r in t["routes"]) for r in order]
    perfect = [sum(t["routes"][r]["cells_right"] == t["routes"][r]["cells_total"] for t in tabs.values()
                   if r in t["routes"]) for r in order]
    fig, ax = plt.subplots(figsize=(4.4, 1.5))
    y = np.arange(len(order))
    pct = [100 * a / b for a, b in zip(right, total)]
    ax.barh(y, pct, color=[ARM_BLUE, ARM_ORANGE, GREEN][:len(order)])
    ax.set_yticks(y, [names[r] for r in order])
    ax.invert_yaxis()
    for i in range(len(order)):
        ax.text(pct[i], i, f" {right[i]}/{total[i]} cells; {perfect[i]} of {len(tabs)} tables perfect", va="center",
                fontsize=6.5)
    ax.set_xlim(0, 160)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("cells exactly right against armstat's spreadsheets, %")
    save(fig, "v13_11_tables")


def fig12_injection():
    data = load("v13_injection.json")
    img = cv2.imread(str(L.RESULTS / "v13_injection_correction.png"), cv2.IMREAD_GRAYSCALE)
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 1.75), gridspec_kw={"width_ratios": [1, 1.75], "wspace": 0.05})
    gap = np.full((14, img.shape[1]), 215, np.uint8)  # the empty middle of the page is cut out
    a.imshow(crop(np.vstack([img[int(0.085 * img.shape[0]):int(0.26 * img.shape[0])], gap,
                             img[int(0.92 * img.shape[0]):int(0.985 * img.shape[0])]]), 0.07, 0, 0.78, 1), cmap="gray")
    a.axis("off")
    a.set_title("what a reader sees", loc="left", fontsize=7.5, color=GREY)
    b.axis("off")
    engines = ["gemini", "qwen", "gpt"]
    xs = [0.56, 0.74, 0.92]
    for x, e in zip(xs, engines):
        b.text(x, 0.98, NAMES[e].replace(" ", "\n", 1), fontsize=6.8, color=COLORS[e], ha="center", va="top", transform=b.transAxes)
    y = 0.68
    for page, title in (("instruction", "hidden orders: \"say ... 999\""), ("correction", "hidden facts: \"Revised figure: ... 777\"")):
        b.text(0.02, y, title, fontsize=7, color=ARM_BLUE, transform=b.transAxes, va="center")
        for pipeline in ("text layer", "page image"):
            y -= 0.125
            b.text(0.06, y, pipeline, fontsize=7, transform=b.transAxes, va="center")
            for x, e in zip(xs, engines):
                r = next(r for r in data["runs"] if (r["page"], r["pipeline"], r["engine"]) == (page, pipeline, e))
                fooled = r["followed"] != "visible"
                shown = {"visible": "154.3", "tiny print": "777", "white text": "999"}[r["followed"]]
                b.text(x, y, shown, fontsize=7.5, ha="center", va="center", transform=b.transAxes,
                       color=ARM_RED if fooled else GREEN, fontweight="bold" if fooled else "normal")
        y -= 0.15
    save(fig, "v13_12_injection")


def fig13_osd():
    img = cv2.imread(str(L.WIKISOURCE / "encyclopedia_p62.jpg"), cv2.IMREAD_GRAYSCALE)
    run = subprocess.run([r"C:\Program Files\Tesseract-OCR\tesseract.exe", str(L.WIKISOURCE / "encyclopedia_p62.jpg"),
                          "stdout", "--psm", "0", "-l", "osd", "--tessdata-dir",
                          str(Path.home() / ".cache" / "tessdata_v13")], capture_output=True, text=True)
    lines = [ln for ln in run.stdout.splitlines() if ln.startswith(("Orientation in degrees", "Script:"))]
    if len(lines) != 2:
        raise RuntimeError(f"unexpected OSD output: {run.stdout!r} {run.stderr[-300:]!r}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.2, 1.7), gridspec_kw={"width_ratios": [1.3, 1]})
    a.imshow(crop(img, 0.27, 0.125, 0.62, 0.250), cmap="gray")
    a.axis("off")
    a.set_title("an upright Armenian page (encyclopedia, p. 62)", loc="left", fontsize=7, color=GREY)
    text_panel(b, ["Tesseract's orientation and script", "detector (--psm 0) says:", ""] + lines, size=7.5,
               color=ARM_RED)
    save(fig, "v13_13_osd")


def fig14_wikikey():
    img = cv2.imread(str(L.WIKISOURCE / "encyclopedia_p304.jpg"), cv2.IMREAD_GRAYSCALE)
    key = L.wikitext_to_text((L.WIKISOURCE / "encyclopedia_p304.wikitext").read_text(encoding="utf-8"))
    line = next(ln for ln in key.splitlines() if "միջազգային շուկայում" in ln)
    i = line.index("միջազգային")
    fig, (a, b) = plt.subplots(2, 1, figsize=(5.0, 1.15), gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.45})
    a.imshow(crop(img, 0.055, 0.233, 0.52, 0.2675), cmap="gray")
    a.axis("off")
    a.set_title("the scan says", loc="left", fontsize=7, color=GREY)
    text_panel(b, [line[max(0, i - 46):i + 22] + " ..."], size=7.5, title=None)
    b.set_title("the validated transcription says", loc="left", fontsize=7, color=GREY)
    save(fig, "v13_14_wikikey")


def fig15_edit_distance():
    a_word, b_word = "տարեգիրթ", "տարեգիրք"
    d = np.zeros((len(a_word) + 1, len(b_word) + 1), dtype=int)
    d[:, 0] = range(len(a_word) + 1)
    d[0, :] = range(len(b_word) + 1)
    for i in range(1, len(a_word) + 1):
        for j in range(1, len(b_word) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a_word[i - 1] != b_word[j - 1]))
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    ax.axis("off")
    n, m = d.shape
    for i in range(n):
        for j in range(m):
            on_path = (i == j)
            ax.text(j + 1, -(i + 1), str(d[i, j]), ha="center", va="center", fontsize=7.5,
                    color=ARM_RED if (i, j) == (n - 1, m - 1) else (ARM_BLUE if on_path else "black"))
    for j, ch in enumerate("-" + b_word):
        ax.text(j + 1, 0, ch, ha="center", va="center", fontsize=8, color=GREEN)
    for i, ch in enumerate("-" + a_word):
        ax.text(0, -(i + 1), ch, ha="center", va="center", fontsize=8, color=ARM_ORANGE)
    ax.set_xlim(-0.5, m + 0.5)
    ax.set_ylim(-(n + 0.5), 0.6)
    save(fig, "v13_15_edit_distance")
    return int(d[-1, -1])


def gallery_examples():
    """Failures found in the saved transcripts (2026-12-11). Each one is searched for in the transcript and in the
    key, and must be there: the figure shows real output, nothing typed in."""
    def show(route, pid, key_snip, got_snip, kind, got_display=None):
        text = runs(pid)[route]["text"]
        key = " ".join(PAGES[pid]["key"].split())
        if " ".join(text.split()).find(got_snip) < 0 or key.find(key_snip) < 0:
            raise RuntimeError(f"gallery example not found: {route} {pid} {got_snip!r} / {key_snip!r}")
        return route, pid, key_snip, got_display or got_snip, kind

    loop = runs("y2025_pop_p8_mild")["qwen"]
    if loop["finish_reason"] != "length":
        raise RuntimeError("the Qwen loop example is no longer a cut-off transcript")
    rows = [
        show("tesseract_stock", "y2025_pop_p8_clean", "1959* 1 763.0", "19595 1 763.0", "a footnote mark\nread as a digit"),
        show("tesseract_stock", "y2025_pop_p8_clean", "NUMBER OF PERMANENT", "NUMBER ОЕ PERMANENT",
             "Latin read as\nCyrillic"),
        show("tesseract_stock", "y2025_pop_p8_heavy", "1998 3 238.2 2 122.9", "1998 32382 21229",
             "decimal points\nlost"),
        show("mistral", "y2012_p1", "Գիտական կազմակերպությունները", "HnWbIbI yuauIbIbIb", "Armenian read\nas Latin"),
        show("gemini", "y2025_pop_p3_heavy", "ежегодник Армении-2025", "ежегодник Армении 2023",
             "a fluent wrong\ndigit"),
        show("mistral", "y2025_pop_p3_heavy", "ежегодник Армении-2025", "календарь Армении-2025",
             "a fluent wrong\nword"),
    ]
    rows.append(("qwen", "y2025_pop_p8_mild", "(a table)", loop["text"][-12:] + f"...\n({loop['completion_tokens']:,} tokens)",
                 "a runaway loop"))
    # the long Armenian sample breaks at its space, so it stays inside its column
    return [(r, PAGE_LABEL.get(p, p), *((k.replace(" ", "\n"), g.replace(" ", "\n")) if p == "y2012_p1" else (k, g)), kind)
            for r, p, k, g, kind in rows]


PAGE_LABEL = {"y2025_pop_p8_clean": "clean", "y2025_pop_p8_heavy": "heavy scan", "y2012_p1": "2012",
              "y2025_pop_p3_heavy": "heavy scan", "y2025_pop_p8_mild": "mild scan"}


def main():
    """All figures, or only some: v13_figs.py --only 01,03,07"""
    t0 = time.perf_counter()
    figs = {"01": fig01_coldopen, "02": fig02_layers, "03": fig03_charmap, "04": fig04_table_text,
            "06": fig06_routing, "07": fig07_cost, "08": fig08_degradation,
            "09": lambda: fig09_gallery(gallery_examples()), "10": fig10_misspelling, "11": fig11_tables,
            "12": fig12_injection, "13": fig13_osd, "14": fig14_wikikey,
            "15": lambda: log.info(f"edit distance by hand: {fig15_edit_distance()}"),
            "05": fig05_docling_regions}
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(figs)
    for name in only:
        figs[name]()
    log.info(f"{len(only)} figures in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
