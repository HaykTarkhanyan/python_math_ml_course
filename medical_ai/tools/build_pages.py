"""Turn the Markdown sources in medical_ai/src into standalone HTML pages.

    ./ma/.venv/Scripts/python.exe medical_ai/tools/build_pages.py            # all pages, ~1 s per page
    ./ma/.venv/Scripts/python.exe medical_ai/tools/build_pages.py 02 P3      # only sources whose name starts with these
    ./ma/.venv/Scripts/python.exe medical_ai/tools/build_pages.py --site llms/15_post_training/rl_explained   # another page set

A source is src/<group>/<name>.md with a YAML header (title, kicker, minutes, summary, optional fast). Next to it may sit
<name>.js (the page's demos), <name>.json (data for that script, as DATA), <name>.bib (its references, cited as [@key]) and img/ (pictures, embedded as base64).
The page goes to <group>/<name>.html; src/index.md goes to index.html. Writing rules: src/WRITING_GUIDE.md.
Needs pandoc on PATH and beautifulsoup4 (in the ma environment). Any problem in a source stops the build with its reason.
"""
import base64
import ctypes
import html
import json
import logging
import mimetypes
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from bs4 import BeautifulSoup

def take_site(args):
    """Remove "--site FOLDER" from the arguments and return the folder (default: medical_ai)."""
    if "--site" in args:
        i = args.index("--site")
        folder = Path(args[i + 1]).resolve()
        del args[i:i + 2]
        if not (folder / "src").is_dir():
            sys.exit(f"--site {folder}: there is no src folder in it")
        return folder
    return Path(__file__).resolve().parents[1]


ARGS = sys.argv[1:]
if sys.platform == "win32":  # low priority, inherited by pandoc and the browser: other work on this PC goes first
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
ROOT = take_site(ARGS)
SRC = ROOT / "src"
SHARED = Path(__file__).resolve().parents[1] / "src"  # page.css and page.js serve every page set
REPO = Path(__file__).resolve().parents[2]
(REPO / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                    handlers=[logging.StreamHandler(), logging.FileHandler(REPO / "logs" / "medical_ai_build.log", encoding="utf-8")])
log = logging.getLogger("build")

BAD_CHARS = {"\u2014": "em dash", "\u2013": "en dash", "\u2018": "curly quote", "\u2019": "curly quote", "\u201c": "curly quote", "\u201d": "curly quote"}
# Bibliography styles print dashes and curly quotes; the house style is plain ASCII punctuation.
PLAIN = str.maketrans({"\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
BOX_LABELS = {"key": "Key idea", "take": "My take", "warn": "Common mistake", "worked": "Worked example", "research": "Open research question", "story": "A case"}
GROUPS = sorted({p.parent.name for p in SRC.glob("*/*.md")})  # fast_track, lessons, papers for medical_ai


class SourceError(ValueError):
    """A problem in a Markdown source that its author has to fix."""


def sources():
    found = [SRC / "index.md"] if (SRC / "index.md").exists() else []
    for group in GROUPS:
        found += sorted((SRC / group).glob("*.md"))
    return found


def read_source(path):
    text = path.read_text(encoding="utf-8")
    match = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
    if not match:
        raise SourceError(f"{path.name}: no YAML header")
    meta = yaml.safe_load(match.group(1))
    for key in ("title", "kicker", "minutes", "summary"):
        if key not in meta:
            raise SourceError(f"{path.name}: the header has no '{key}'")
    for file in (path, path.with_suffix(".js")):
        if file.exists():
            for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
                for char, name in BAD_CHARS.items():
                    if char in line:
                        raise SourceError(f"{file.name}:{number}: {name}: {line.strip()[:90]}")
    return meta, match.group(2)


def to_html(path, body):
    command = ["pandoc", "--from=markdown-smart", "--to=html5", "--mathml", "--wrap=none", "--columns=20", "--section-divs=false"]
    bib = path.with_suffix(".bib")
    if bib.exists():
        command += ["--citeproc", f"--bibliography={bib}", "--metadata=link-citations:true"]
    elif re.search(r"\[@\w", body):
        raise SourceError(f"{path.name}: cites references but {bib.name} does not exist")
    done = subprocess.run(command, input=body, capture_output=True, encoding="utf-8")
    if done.returncode or "WARNING" in done.stderr:
        raise SourceError(f"{path.name}: pandoc: {done.stderr.strip()[:600]}")
    return done.stdout.translate(PLAIN)


def embed_images(soup, path):
    for img in soup.find_all("img"):
        src = img["src"]
        if src.startswith("data:"):
            continue
        file = (path.parent / src).resolve()
        if not file.is_file():
            raise SourceError(f"{path.name}: image {src} does not exist")
        mime = mimetypes.guess_type(file.name)[0]
        img["src"] = f"data:{mime};base64,{base64.b64encode(file.read_bytes()).decode('ascii')}"
        if not img.get("alt"):
            raise SourceError(f"{path.name}: image {src} has no caption")


def shape_boxes(soup, path):
    for name, label in BOX_LABELS.items():
        for box in soup.select(f"div.{name}"):
            tag = soup.new_tag("span", attrs={"class": "boxlabel"})
            title = box.attrs.pop("data-title", None) or box.attrs.pop("title", None)
            tag.string = f"{label}: {title}" if title else label
            box.insert(0, tag)
    for box in soup.select("div.q"):
        first = box.find(True, recursive=False)
        if first is None or first.name != "p" or first.find_next_sibling() is None:
            raise SourceError(f"{path.name}: a .q block needs a question paragraph and then an answer: {box.get_text()[:80]!r}")
        details = soup.new_tag("details", attrs={"class": "q"})
        summary = soup.new_tag("summary")
        for child in list(first.contents):
            summary.append(child.extract())
        first.extract()
        answer = soup.new_tag("div", attrs={"class": "answer"})
        for child in list(box.contents):
            answer.append(child.extract())
        details.append(summary)
        details.append(answer)
        box.replace_with(details)
    for box in soup.select("div.check"):
        tag = soup.new_tag("span", attrs={"class": "boxlabel"})
        tag.string = "Check yourself (answer first, then open)"
        box.insert(0, tag)
    for box in soup.select("div.demo"):
        if not box.get("id"):
            raise SourceError(f"{path.name}: a .demo block has no id")
        title = box.attrs.pop("data-title", None) or box.attrs.pop("title", None)
        if not title:
            raise SourceError(f"{path.name}: demo #{box['id']} has no title")
        tag = soup.new_tag("p", attrs={"class": "demotitle"})
        tag.string = f"Try it: {title}"
        box.insert(0, tag)


def shape_tables(soup, path):
    for table in soup.find_all("table"):
        if not table.find("colgroup"):
            n = max(len(row.find_all(["td", "th"])) for row in table.find_all("tr"))
            group = soup.new_tag("colgroup")
            for _ in range(n):
                group.append(soup.new_tag("col", attrs={"style": f"width: {100 / n:.1f}%"}))
            table.insert(0, group)
        table.wrap(soup.new_tag("div", attrs={"class": "table"}))


def sections(soup, path, numbered=True):
    """Wrap every h2 and what follows it in a collapsible section; return the outline."""
    toc, number = [], 0
    for h2 in soup.find_all("h2"):
        if not h2.get("id"):
            raise SourceError(f"{path.name}: heading without an id: {h2.get_text()}")
        number += 1
        box = soup.new_tag("details", attrs={"class": "sec", "id": h2["id"], "open": ""})
        del h2["id"]
        follow = []
        for node in h2.next_siblings:
            if getattr(node, "name", None) == "h2":
                break
            follow.append(node)
        h2.insert_before(box)
        summary = soup.new_tag("summary")
        box.append(summary)
        summary.append(h2.extract())
        if numbered:
            h2.insert(0, f"{number}. ")
        for node in follow:
            box.append(node.extract())
        subs = [(h3["id"], h3.get_text()) for h3 in box.find_all("h3") if h3.get("id")]
        toc.append((box["id"], re.sub(r"^\d+\. ", "", h2.get_text()), subs))
    if not toc:
        raise SourceError(f"{path.name}: no sections (## headings)")
    return toc


def pager(path, order):
    if path.parent == SRC:
        return ""
    i = order.index(path)
    parts = []
    for step, arrow in ((-1, "Back: {}"), (1, "Next: {}")):
        j = i + step
        if 0 <= j < len(order) and order[j].parent == path.parent:
            title = read_source(order[j])[0]["title"]
            parts.append(f'<a href="{order[j].stem}.html">{html.escape(arrow.format(title))}</a>')
        else:
            parts.append("<span></span>")
    return f'<div class="pager">{"".join(parts)}</div>'


def page_table(group, order):
    """The overview's list of one group: a tick, the linked title with its summary, and the time."""
    rows = []
    for source in (p for p in order if p.parent.name == group):
        meta = read_source(source)[0]
        fast = f'<br><span class="fastline">Fast track: {html.escape(meta["fast"])}</span>' if meta.get("fast") and group == "lessons" else ""
        rows.append(f'<tr><td><input type="checkbox" data-done="{source.stem}" aria-label="finished"></td><td>{html.escape(re.sub(r"[A-Z]{3,}", lambda m: m.group(0).capitalize(), meta["kicker"]))}</td>'
                    f'<td><a href="{group}/{source.stem}.html"><b>{html.escape(meta["title"])}</b></a><br>{html.escape(meta["summary"])}{fast}</td><td>{meta["minutes"]} min</td></tr>')
    return ('<table class="plan"><colgroup><col style="width:7%"><col style="width:15%"><col style="width:66%"><col style="width:12%"></colgroup>'
            f'<thead><tr><th>Done</th><th>Page</th><th>What it is about</th><th>Time</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')


def build(path, order):
    meta, body = read_source(path)
    is_index = path.parent == SRC
    if is_index:  # lines such as [[PAGES lessons]] become the list of that group
        body = re.sub(r"^\[\[PAGES (\w+)\]\]$", lambda m: f"```{{=html}}\n{page_table(m.group(1), order)}\n```", body, flags=re.M)
    soup = BeautifulSoup(to_html(path, body), "html.parser")
    refs = soup.find("div", id="refs")
    if refs is not None:
        head = soup.new_tag("h2", id="sources")
        head.string = "Sources"
        refs.insert_before(head)
        refs["class"] = "references"
    embed_images(soup, path)
    shape_boxes(soup, path)
    shape_tables(soup, path)
    toc = sections(soup, path, numbered=not is_index)
    ids = [t["id"] for t in soup.find_all(id=True)]
    twice = {i for i in ids if ids.count(i) > 1}
    if twice:
        raise SourceError(f"{path.name}: ids used twice: {sorted(twice)}")

    outline = "".join(
        f'<li><a href="#{i}">{html.escape(text)}</a>'
        + ("<ul>" + "".join(f'<li><a href="#{si}">{html.escape(st)}</a></li>' for si, st in subs) + "</ul>" if subs else "") + "</li>"
        for i, text, subs in toc)
    script = path.with_suffix(".js")
    page_js = script.read_text(encoding="utf-8") if script.exists() else ""
    data = path.with_suffix(".json")
    if data.exists():  # a page's data set, available to its script as DATA
        blob = json.dumps(json.loads(data.read_text(encoding="utf-8")), ensure_ascii=False).replace("</", "<\\/")
        page_js = f"const DATA = {blob};\n{page_js}"
    demos = [d["id"] for d in soup.select("div.demo")]
    for name in demos:
        if f'"{name}"' not in page_js:
            raise SourceError(f"{path.name}: demo #{name} is never drawn in {script.name}")
    home = "" if is_index else '<a href="../index.html">All pages</a>'
    chips = f"<li>{meta['minutes']}</li>" if isinstance(meta["minutes"], str) else f"<li>about {meta['minutes']} min</li>"
    chips += "".join(f"<li>{html.escape(str(c))}</li>" for c in meta.get("chips", []))
    fast = f'<p class="fast"><b>Fast track:</b> {html.escape(meta["fast"])}</p>' if meta.get("fast") else ""
    done = "" if is_index else (f'<p class="done-row"><label><input type="checkbox" data-done="{path.stem}"> I finished this page '
                                "(shown on the overview page, saved in this browser only)</label></p>")
    page = (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(meta['title'])}</title><style>\n{(SHARED / 'page.css').read_text(encoding='utf-8')}</style></head><body><main>"
        f'<div class="topbar"><span>{home}</span><button id="theme-btn" type="button">Theme: auto</button></div>'
        f'<p class="kicker">{html.escape(meta["kicker"])}</p><h1>{html.escape(meta["title"])}</h1><p class="sub">{html.escape(meta["summary"])}</p>'
        f'<ul class="meta">{chips}</ul>{fast}<nav class="toc" aria-label="Contents"><b>Contents</b><ol>{outline}</ol></nav>'
        f"{soup}{done}{pager(path, order)}</main>\n<script>\n{(SHARED / 'page.js').read_text(encoding='utf-8')}\n{page_js}\n</script></body></html>\n")
    target = ROOT / "index.html" if is_index else ROOT / path.parent.name / f"{path.stem}.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(page, encoding="utf-8", newline="\n")
    listed = soup.find("div", class_="references")
    words = len(soup.get_text(" ").split()) - (len(listed.get_text(" ").split()) if listed else 0)
    return f"{target.relative_to(ROOT).as_posix()}: {words} words without sources, {len(demos)} demos, {len(soup.select('details.q'))} questions, {len(page) / 1024:.0f} KB"


def main():
    start = time.time()
    order = sources()
    wanted = ARGS
    chosen = [p for p in order if not wanted or any(p.stem.startswith(w) for w in wanted)]
    if not chosen:
        log.error("no source matches %s", wanted)
        return 2
    failed = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        for path, job in [(p, pool.submit(build, p, order)) for p in chosen]:
            try:
                log.info(job.result())
            except SourceError as error:
                failed += 1
                log.error("NOT BUILT: %s", error)
    log.info("%d of %d pages built in %.1f s", len(chosen) - failed, len(chosen), time.time() - start)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
