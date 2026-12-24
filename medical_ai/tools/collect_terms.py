"""Collect the terms of all cheat sheets and glossaries for the page "All the words" (fast_track/03_words).

    python -I medical_ai/tools/collect_terms.py        # under a second, writes medical_ai/src/fast_track/03_words.json

Reads the two-column tables under the headings with the ids cheat, glossary, words and vocabulary in src/lessons and src/papers.
The same term from several pages is kept once (the lesson wins over the paper), with all pages named. Rebuild 03_words afterwards.
"""
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
SECTIONS = ("cheat", "glossary", "words", "vocabulary")


def plain(cell):
    cell = re.sub(r"\[@[^\]]*\]", "", cell)
    cell = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", cell)
    cell = re.sub(r"\*\*|(?<!\w)\*|\*(?!\w)|`", "", cell)
    cell = re.sub(r"\$([^$]*)\$", lambda m: re.sub(r"\\(text|mathrm)\{([^}]*)\}", r"\2", m.group(1)).replace("\\", "").replace("{", "").replace("}", ""), cell)
    return re.sub(r"\s+", " ", cell).strip().rstrip(".")


def tables(text):
    blocks = [m.group(2) for m in re.finditer(r"^## [^\n]*\{#(\w+)\}\n(.*?)(?=^## |\Z)", text, re.S | re.M) if m.group(1) in SECTIONS]
    blocks += re.findall(r"^### Words[^\n]*\n(.*?)(?=^##|\Z)", text, re.S | re.M)  # the vocabulary part of lesson 1
    for block in blocks:
        rows = [line for line in block.splitlines() if line.startswith("|")]
        for i, line in enumerate(rows):
            cells = [c for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            if len(cells) == 2 and not re.fullmatch(r"[\s:|-]+", line) and not (i + 1 < len(rows) and re.fullmatch(r"[\s:|-]+", rows[i + 1])):
                yield plain(cells[0]), plain(cells[1])


def main():
    terms = {}
    for path in sorted((SRC / "lessons").glob("*.md")) + sorted((SRC / "papers").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        page = re.search(r'^kicker: "(.*?)"', text, re.M).group(1).replace("LESSON", "Lesson").replace("PAPER", "Paper")
        n = 0
        for term, meaning in tables(text):
            n += 1
            key = re.sub(r"[^a-z0-9]", "", term.lower())
            if key in terms:
                terms[key]["p"].append({"n": page, "u": f"../{path.parent.name}/{path.stem}.html"})
            else:
                terms[key] = {"t": term, "m": meaning, "p": [{"n": page, "u": f"../{path.parent.name}/{path.stem}.html"}]}
        print(f"{page}: {n} terms")
        if n < 5:
            sys.exit(f"{path.name}: only {n} terms found, is its table under one of the ids {SECTIONS}?")
    words = sorted(terms.values(), key=lambda w: w["t"].lower())
    (SRC / "fast_track" / "03_words.json").write_text(json.dumps(words, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")
    print(len(words), "different terms")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
