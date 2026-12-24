"""Export an executed notebook to one standalone HTML page for reading in a browser: the JupyterLab
look (nbconvert's "lab" template), images embedded, a table of contents at the top, and every "#" and
"##" section collapsible (<details open>). It never runs the notebook: it shows the saved outputs.

Run (~5 s):
    ./ma/.venv/Scripts/python.exe non_essential/notebook_to_html.py llms/01_tokenization/02_armenian_tokens_solution.ipynb
Writes the .html next to the notebook. Fails if the page would still load anything from the internet.
"""
import argparse
import logging
import re
import sys
import time
from pathlib import Path

import nbformat
from bs4 import BeautifulSoup
from nbconvert import HTMLExporter

REPO_ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"^(#{1,2}) ")
CSS = """
nav.toc { border: 1px solid #ccc; border-radius: 6px; padding: 8px 18px; margin: 12px 0 20px; background: #fafafa; }
nav.toc ul { margin: 4px 0; padding-left: 18px; }
nav.toc li.l2 { margin-left: 18px; font-size: 0.95em; }
details.sec { margin: 6px 0; }
details.sec > summary { cursor: pointer; list-style-position: outside; }
details.sec > summary > h1, details.sec > summary > h2 { display: inline-block; margin: 8px 0; }
details.sec.l2 { margin-left: 4px; }
"""

# --dark: nbconvert's dark theme plus a page layout: contents on the left, wider text, chart images turned dark
DARK_CSS = """
body, nav.toc, details.sec > summary, details.sec > summary h2, h1 { font-family: "Segoe UI", system-ui, -apple-system, sans-serif !important; }
:root, body { --bg: #14161b; --card: #1c1f27; --line: #2d323e; --text: #dfe3ea; --accent: #7aa2ff; --orange: #f2a800; }
body, body.jp-Notebook, main { background: var(--bg) !important; color: var(--text); }
main { max-width: 1020px; margin: 0 auto; padding: 24px 28px 80px; }
.jp-RenderedMarkdown, .jp-RenderedHTMLCommon { color: var(--text) !important; font-size: 17px; line-height: 1.65; }
.jp-RenderedMarkdown a, nav.toc a { color: var(--accent) !important; text-decoration: none; }
.jp-RenderedMarkdown strong { color: #fff; }
.jp-RenderedMarkdown code { background: #262a35 !important; color: #ffd479 !important; padding: 2px 6px; border-radius: 5px; }
.jp-RenderedMarkdown blockquote { border-left: 4px solid var(--orange); background: var(--card); padding: 8px 16px; border-radius: 0 8px 8px 0; }
h1 { color: #fff !important; font-size: 32px !important; }
details.sec > summary { border-bottom: 1px solid var(--line); padding: 6px 0; margin-top: 26px; }
details.sec > summary h2 { color: #fff !important; font-size: 25px !important; }
.jp-RenderedMarkdown h3 { color: var(--orange) !important; font-size: 20px !important; }
.jp-InputPrompt, .jp-OutputPrompt { display: none !important; }
.jp-InputArea-editor { background: var(--card) !important; border: 1px solid var(--line) !important; border-left: 3px solid var(--accent) !important; border-radius: 8px; }
.jp-InputArea-editor pre, .jp-OutputArea-output pre { font-size: 14.5px !important; line-height: 1.55 !important; }
.jp-InputArea-editor .highlight { padding: 8px 12px; background: transparent !important; }
.jp-OutputArea-output { background: #101217 !important; border-radius: 8px; padding: 8px 14px !important; margin-top: 6px; }
.jp-OutputArea-output pre { color: #cfe8cf !important; white-space: pre-wrap; word-break: break-word; }
.jp-OutputArea-output .highlight, .jp-OutputArea-output .highlight pre { background: transparent !important; }
.jp-RenderedImage { background: transparent !important; }
.jp-RenderedImage img { filter: invert(0.9) hue-rotate(180deg); border-radius: 8px; max-width: 100%; }
table.dataframe, .jp-RenderedHTMLCommon table { color: var(--text) !important; font-size: 14.5px !important; }
.jp-RenderedHTMLCommon tbody tr:nth-child(odd) { background: #1a1d25 !important; }
.jp-RenderedHTMLCommon tbody tr:nth-child(even) { background: #14161b !important; }
.jp-RenderedHTMLCommon tbody tr:hover { background: #283150 !important; }
nav.toc { background: var(--card); border: 1px solid var(--line); color: var(--text); }
@media (min-width: 1250px) {
  nav.toc { position: fixed; left: 0; top: 0; bottom: 0; width: 250px; margin: 0; border-radius: 0; border-width: 0 1px 0 0;
            overflow-y: auto; padding: 22px 16px; box-sizing: border-box; }
  nav.toc ul { list-style: none; padding-left: 0; }
  nav.toc li, nav.toc li.l2 { margin: 0; }
  nav.toc a { display: block; padding: 7px 10px; border-radius: 6px; color: var(--text) !important; font-size: 14.5px; }
  nav.toc a:hover { background: #283150; }
  main { margin-left: max(280px, calc(50vw - 400px)); }
}
"""

log = logging.getLogger("notebook_to_html")


def split_at_headings(nb):
    """One heading per markdown cell, at its top, so sections can be cut between cells."""
    cells = []
    for c in nb.cells:
        if c.cell_type != "markdown":
            cells.append(c)
            continue
        chunks, cur, fence = [], [], False
        for line in c.source.splitlines():
            if line.lstrip().startswith("```"):
                fence = not fence
            if not fence and HEADING.match(line) and any(x.strip() for x in cur):
                chunks.append(cur)
                cur = []
            cur.append(line)
        chunks.append(cur)
        cells += [nbformat.v4.new_markdown_cell("\n".join(ch).strip("\n")) for ch in chunks if any(x.strip() for x in ch)]
    nb.cells = cells
    return nb


def sectioned(html):
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main")
    cells = main.find_all("div", class_="jp-Cell", recursive=False)
    if not cells:
        raise ValueError("no top-level cells under <main>: the nbconvert template changed")
    root, stack, toc, title_seen = soup.new_tag("div"), [], [], False
    stack.append((0, root))
    for cell in cells:
        cell.extract()
        h = cell.find(["h1", "h2"]) if "jp-MarkdownCell" in cell["class"] else None
        rendered = cell.find(class_="jp-RenderedMarkdown")
        is_top = h is not None and rendered is not None and rendered.find(True) is h
        if is_top and not title_seen and h.name == "h1":       # the notebook's title stays a plain h1
            title_seen = True
            root.append(cell)
            root.append(soup.new_tag("nav", attrs={"class": "toc", "id": "toc"}))
            continue
        if not is_top:
            stack[-1][1].append(cell)
            continue
        level = int(h.name[1])
        while stack[-1][0] >= level:
            stack.pop()
        for a in h.find_all("a", class_="anchor-link"):
            a.decompose()
        sec_id = h.get("id") or f"sec-{len(toc)}"
        det = soup.new_tag("details", attrs={"class": f"sec l{level}", "open": "", "id": sec_id})
        summary = soup.new_tag("summary")
        h.extract()
        summary.append(h)
        det.append(summary)
        if rendered.get_text(strip=True):                      # the rest of the cell, if any
            det.append(cell)
        stack[-1][1].append(det)
        stack.append((level, det))
        toc.append((level, sec_id, h.get_text(strip=True)))
    nav = root.find("nav", id="toc")
    if nav is None:
        raise ValueError("the notebook has no '#' title cell to put the table of contents under")
    nav.append(BeautifulSoup("<b>Contents</b><ul>" + "".join(
        f'<li class="l{lv}"><a href="#{i}">{t}</a></li>' for lv, i, t in toc) + "</ul>", "html.parser"))
    for child in list(root.children):
        main.append(child.extract())
    style = soup.new_tag("style")
    style.string = CSS
    soup.head.append(style)
    return soup


def strip_remote(soup, has_math):
    """Drop the CDN scripts nbconvert adds (require.js always, MathJax when there is no math)."""
    for s in soup.find_all("script", src=True):
        if "require" in s["src"] or ("mathjax" in s["src"].lower() and not has_math):
            s.decompose()
    remote = [t for t in soup.find_all(["script", "link", "img"])
              if (t.get("src") or t.get("href") or "").startswith(("http://", "https://"))]
    if remote:
        raise ValueError(f"the page still loads from the internet: {[str(t)[:80] for t in remote]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook", type=Path)
    ap.add_argument("--dark", action="store_true", help="dark theme, contents on the left")
    args = ap.parse_args()
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(REPO_ROOT / "logs" / "notebook_to_html.log", encoding="utf-8")):
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    t0 = time.perf_counter()
    nb = nbformat.read(args.notebook, as_version=4)
    # real LaTeX ($$...$$, \(...\), or $...\command...$), not a dollar amount like "$0.0005"
    has_math = any(re.search(r"\$\$|\\\(|\$[^$\n]*\\[A-Za-z]+[^$\n]*\$", c.source)
                   for c in nb.cells if c.cell_type == "markdown")
    body, _ = HTMLExporter(template_name="lab", embed_images=True, theme="dark" if args.dark else "light").from_notebook_node(split_at_headings(nb))
    soup = sectioned(body)
    strip_remote(soup, has_math)
    if args.dark:
        style = soup.new_tag("style")
        style.string = DARK_CSS
        soup.head.append(style)
    out = args.notebook.with_suffix(".html")
    out.write_text(str(soup), encoding="utf-8")
    log.info(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
