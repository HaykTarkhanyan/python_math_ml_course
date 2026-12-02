"""Read the instructor's review comments out of a deck's `_notes.pdf` (Edge highlights, notes, ink).

The instructor reviews a deck by opening `NN_topic_notes.pdf` in Edge, highlighting text and typing a comment on each
highlight, then saving. This script turns that into the first section of the deck's review file, so no comment is
missed and every one keeps its exact wording.

What it reads (PyMuPDF):
  Highlight / Underline / StrikeOut / Squiggly  -> the comment typed on it + the text under the highlight
  Text (sticky note) / FreeText                 -> the comment + the slide text next to it
  Ink (pen strokes)                             -> counted per page; ink has no text, so look at the rendered page
Each row also gets the slide title (the largest text at the top of the page).

Usage (~1 s):
  ./ma/.venv/Scripts/python.exe non_essential/deck_pdf_comments.py llms/04_rag/10_rag_generation_eval_notes.pdf
      prints the C1..Cn table
  ... --append llms/04_rag/10_rag_generation_eval_REVIEW.md
      appends it as "Round K: the instructor's comments in the notes PDF" (K counted from the file)
  ... --keep-copy
      copies the commented PDF to NN_topic_notes_reviewN.pdf (next free N, verified byte-identical), so the
      `_notes.pdf` can be refreshed from the new clean PDF afterwards without losing the comments
  ... --render DIR
      saves each commented page as PNG with the highlights visible
  ... --json FILE
      writes every annotation as JSON

The deck can also be given as its `.tex` or clean `.pdf`; the script then opens the sibling `_notes.pdf`.
Exit 1 when the PDF holds no annotations (it says whether the file is still a plain copy of the clean PDF, which
usually means Edge did not save). Workflow: `.claude/skills/deck-pdf-comments/SKILL.md`.
"""

import argparse
import filecmp
import json
import logging
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pymupdf

REPO = Path(__file__).resolve().parent.parent
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stderr),
                              logging.FileHandler(REPO / "logs" / "deck_pdf_comments.log", encoding="utf-8")])
log = logging.getLogger("deck_pdf_comments")

MARKUP = {"Highlight", "Underline", "StrikeOut", "Squiggly"}
NOTE = {"Text", "FreeText"}
ROUND_MARK = "the instructor's comments in the notes PDF"


def notes_pdf_for(arg):
    p = Path(arg)
    if p.suffix == ".tex" or (p.suffix == ".pdf" and not p.stem.endswith("_notes") and "_notes_review" not in p.stem):
        p = p.with_name(p.stem + "_notes.pdf")
    if not p.exists():
        raise FileNotFoundError(f"no such notes PDF: {p}")
    return p


def clean_pdf_for(notes):
    stem = re.sub(r"_notes(_review\d+)?$", "", notes.stem)
    return notes.with_name(stem + ".pdf")


def flat(text):
    return re.sub(r"\s+", " ", text or "").strip()


def slide_title(page):
    """The largest text in the top 15% of the page (Beamer frame title); '(no title)' on plain frames."""
    top = page.rect.height * 0.15
    spans = [s for b in page.get_text("dict")["blocks"] for line in b.get("lines", []) for s in line["spans"]
             if s["bbox"][3] <= top and s["text"].strip()]
    if not spans:
        return "(no title)"
    size = max(s["size"] for s in spans)
    return flat(" ".join(s["text"] for s in spans if abs(s["size"] - size) < 0.5)) or "(no title)"


def read_annotations(pdf_path):
    doc = pymupdf.open(pdf_path)
    rows, ink = [], {}
    for page in doc:
        title = slide_title(page)
        for a in page.annots():
            kind = a.type[1]
            if kind == "Ink":
                ink[page.number + 1] = ink.get(page.number + 1, 0) + 1
                continue
            if kind not in MARKUP | NOTE:
                if kind not in {"Link", "Widget", "Popup"}:
                    log.warning("p%d: skipped annotation type %s", page.number + 1, kind)
                continue
            if kind in MARKUP and a.vertices:
                v = a.vertices
                under = " ".join(page.get_textbox(pymupdf.Quad(v[i:i + 4]).rect) for i in range(0, len(v), 4))
            else:
                under = page.get_textbox(a.rect + (-6, -6, 6, 6))
            rows.append({"page": page.number + 1, "slide": title, "type": kind,
                         "comment": flat(a.info.get("content", "")), "highlighted": flat(under)[:220]})
    return rows, ink, doc.page_count


def table(rows, ink):
    esc = lambda s: s.replace("|", "\\|")
    out = ["| C | Page | Slide | Highlighted | Comment (verbatim) | Q | Planned fix |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        comment = r["comment"] or "(no text: a bare highlight)"
        out.append(f"| C{i} | {r['page']} | {esc(r['slide'])} | \"{esc(r['highlighted'])}\" | \"{esc(comment)}\" |  |  |")
    for page, n in sorted(ink.items()):
        out.append(f"| ink | {page} | | | {n} pen stroke(s): look at the rendered page |  |  |")
    return "\n".join(out)


def next_copy_name(notes):
    # one past the highest existing N, so a hand-made _review2 (before this script existed) is not followed by _review1
    stem = re.sub(r"_notes$", "", notes.stem)
    taken = [int(m.group(1)) for p in notes.parent.glob(f"{stem}_notes_review*.pdf")
             if (m := re.fullmatch(rf"{re.escape(stem)}_notes_review(\d+)", p.stem))]
    return notes.with_name(f"{stem}_notes_review{max(taken, default=0) + 1}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("deck", help="the deck's _notes.pdf (or its .tex / clean .pdf)")
    ap.add_argument("--append", metavar="REVIEW.md", help="append the table to this review file as a new round")
    ap.add_argument("--keep-copy", action="store_true", help="copy the commented PDF to _notes_reviewN.pdf")
    ap.add_argument("--render", metavar="DIR", help="save every commented page as PNG")
    ap.add_argument("--json", metavar="FILE", help="write the annotations as JSON")
    args = ap.parse_args()
    t0 = time.time()

    notes = notes_pdf_for(args.deck)
    rows, ink, n_pages = read_annotations(notes)
    log.info("%s: %d comments, ink on %d page(s), %d pages", notes.name, len(rows), len(ink), n_pages)
    if not rows and not ink:
        clean = clean_pdf_for(notes)
        same = clean.exists() and filecmp.cmp(clean, notes, shallow=False)
        log.error("no annotations in %s%s", notes.name,
                  " - it is byte-identical to the clean PDF, so the comments were probably never saved"
                  " (save in Edge, or check that the right file was open)" if same else "")
        sys.exit(1)

    text = table(rows, ink)
    print(text)

    if args.json:
        Path(args.json).write_text(json.dumps({"pdf": str(notes), "comments": rows, "ink": ink}, indent=1,
                                              ensure_ascii=False), encoding="utf-8")
        log.info("wrote %s", args.json)

    if args.render:
        out = Path(args.render)
        out.mkdir(parents=True, exist_ok=True)
        doc = pymupdf.open(notes)
        for p in sorted({r["page"] for r in rows} | set(ink)):
            doc[p - 1].get_pixmap(dpi=110).save(out / f"p{p:02d}.png")
        log.info("rendered %d page(s) to %s", len({r['page'] for r in rows} | set(ink)), out)

    copy = None
    if args.keep_copy:
        copy = next_copy_name(notes)
        shutil.copy2(notes, copy)
        if not filecmp.cmp(notes, copy, shallow=False):
            log.error("copy differs from the original: %s", copy)
            sys.exit(1)
        log.info("kept the commented PDF as %s", copy.name)

    if args.append:
        review = Path(args.append)
        old = review.read_text(encoding="utf-8") if review.exists() else f"# Review of {clean_pdf_for(notes).stem}\n"
        # rounds written by hand before this script ("... review round 2: 22 comments") count too
        k = max([old.count(ROUND_MARK)] + [int(n) for n in re.findall(r"(?im)^#.*\bround (\d+)", old)]) + 1
        when = datetime.now().strftime("%Y-%m-%d %H:%M")
        kept = f" The commented PDF is kept as `{copy.name}`." if copy else ""
        section = (f"\n\n---\n\n# Round {k}: {ROUND_MARK} ({len(rows)}), {when}\n\n"
                   f"Source: `{notes.name}`, read with `non_essential/deck_pdf_comments.py`.{kept} Comment text verbatim "
                   f"(typos kept); \"Q\" = a matching earlier finding; fill in \"Planned fix\" before changing the "
                   f"deck.\n\n{text}\n")
        review.write_text(old.rstrip("\n") + section, encoding="utf-8")
        log.info("appended round %d to %s", k, review)
    log.info("done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
