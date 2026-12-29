"""Turns one lesson (.qmd or .ipynb) into clean HTML plus the facts the templates need.

Pandoc does the parsing, as it does inside Quarto, so heading ids and links into a page stay the same.
Everything after that is ours: videos, link rows, problems, callouts, notebook cells, images.
"""
import base64
import hashlib
import html
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import lxml.html
import yaml
from lxml import etree
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/HaykTarkhanyan/python_math_ml_course"
HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
VIDEO = re.compile(r"^https?://(?:www\.|m\.)?(?:youtu\.be/|youtube\.com/(?:watch\?(?:[^#]*&)?v=|live/|shorts/))([\w-]{11})")
START = re.compile(r"[?&](?:t|start)=(\d+)")
FRONT = re.compile(r"\A\s*---\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
DATA_URI = re.compile(r"data:image/(png|jpeg|jpg|gif|webp);base64,([A-Za-z0-9+/=\s]+?)(?=[)\"'])")
EMOJI = re.compile(r"^((?:[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u25B6][\uFE0F\u200D]*)+)\s*")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
NO_CAPTION = re.compile(r"(?i)\s*(image|alt text|img|[\w-]+\.(png|jpe?g|gif))?\s*")     # a file name says nothing
RESOURCE_ICONS = {"🎞": "slides", "📝": "notes", "💻": "code", "📓": "code", "🛠": "practice", "🗂": "practice", "📚": "book", "🎙": "video"}
CALLOUT_NAMES = {"note": "Note", "tip": "Tip", "warning": "Warning", "important": "Important", "caution": "Caution"}
OWN_BOXES = {"links": "Հղումներ / Links", "misc": "Misc", "math": "Math"}     # `custom-callout` in _quarto.yml: folded at first


class Stash:
    """Finished HTML that must not go through the parser again. A token stands in for it until the end."""

    def __init__(self):
        self.items = []

    def put(self, markup):
        self.items.append(markup)
        return f"\ue000{len(self.items) - 1}\ue001"

    def restore(self, text):
        # Twice: a stashed notebook cell can hold a token of its own.
        for _ in range(2):
            text = re.sub("\ue000(\\d+)\ue001", lambda m: self.items[int(m[1])], text)
        return text


def element(markup):
    return lxml.html.fragment_fromstring(markup)


def text_of(node):
    """Text without formulas, scripts and tokens."""
    parts = []

    def walk(n):
        if not isinstance(n.tag, str) or n.tag in ("script", "style", "svg"):
            return
        if n.text:
            parts.append(n.text)
        for child in n:
            walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(node)
    return re.sub(r"\s+", " ", re.sub("\ue000\\d+\ue001", " ", "".join(parts))).strip()


def inner_html(node):
    return html.escape(node.text or "", quote=False) + "".join(lxml.html.tostring(c, encoding="unicode") for c in node)


def replace(old, new):
    new.tail = old.tail
    old.getparent().replace(old, new)


def drop(node):
    """Remove a node but keep the text that follows it."""
    parent, tail = node.getparent(), node.tail
    if tail:
        before = node.getprevious()
        if before is not None:
            before.tail = (before.tail or "") + tail
        else:
            parent.text = (parent.text or "") + tail
    parent.remove(node)


def colour(code, language):
    try:
        lexer = get_lexer_by_name({"ipython3": "python", "": "text"}.get(language, language), stripnl=False)
    except ClassNotFound:
        lexer = get_lexer_by_name("text")
    return highlight(code.rstrip("\n"), lexer, HtmlFormatter(nowrap=True)).rstrip("\n")


def code_block(code, language):
    return f'<div class="code" data-lang="{html.escape(language)}"><pre><code>{colour(code, language)}</code></pre></div>'


# ---------------------------------------------------------------- notebooks

def joined(value):
    text = "".join(value) if isinstance(value, list) else value
    # An emoji cut in half (printed by a string-slicing example) cannot be written to a file: it becomes a �.
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def clean_table(markup):
    """A dataframe's own HTML without the scripts, styles and buttons Colab and pandas add."""
    node = lxml.html.fragment_fromstring(markup, create_parent="div")
    for junk in node.xpath(".//script|.//style|.//button|.//*[contains(@class,'colab-df-buttons')]"):
        drop(junk)
    for tag in node.iter():
        for name in [n for n in tag.attrib if n.lower().startswith("on") or tag.attrib[n].strip().lower().startswith("javascript:")]:
            del tag.attrib[name]
    for tag in node.iter("table", "tr", "td", "th"):
        for name in ("border", "style"):
            tag.attrib.pop(name, None)
    return f'<div class="out-html">{inner_html(node)}</div>'


def cell_output(out, output_image):
    kind = out["output_type"]
    if kind == "stream":
        text = ANSI.sub("", joined(out["text"]))
        return f'<pre class="out">{html.escape(text)}</pre>' if text.strip() else ""
    if kind == "error":
        trace = ANSI.sub("", "\n".join(out["traceback"]))
        last = f"{out['ename']}: {out['evalue']}".strip().splitlines()[0]
        return (f'<details class="out-error"><summary>{html.escape(last)}</summary>'
                f'<pre class="out">{html.escape(trace)}</pre></details>')
    data = out["data"]
    if "application/vnd.plotly.v1+json" in data:
        figure = data["application/vnd.plotly.v1+json"]
        spec = json.dumps({k: figure[k] for k in ("data", "layout", "frames") if figure.get(k)}, ensure_ascii=False).replace("</", "<\\/")
        return f'<div class="plot"><script type="application/json">{spec}</script></div>'
    if "text/html" in data:
        return clean_table(joined(data["text/html"]))
    if "image/svg+xml" in data:
        return f'<div class="out-html">{joined(data["image/svg+xml"])}</div>'
    for mime in ("image/png", "image/jpeg", "image/gif"):
        if mime in data:
            return f'<p>{output_image(base64.b64decode(joined(data[mime])), mime.split("/")[1])}</p>'
    if data and "text/plain" not in data:
        raise ValueError(f"an output with only {', '.join(data)}: content.py cannot show that")
    text = joined(data.get("text/plain", ""))
    return f'<pre class="out">{html.escape(ANSI.sub("", text))}</pre>' if text.strip() else ""


def read_notebook(path, save_image, output_image, stash):
    """(front matter, Markdown with a raw block where every code cell was)."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    language = notebook["metadata"].get("language_info", {}).get("name", "python")
    front, parts = "", []
    for cell in notebook["cells"]:
        source = joined(cell["source"])
        if cell["cell_type"] == "raw" or (not front and not parts and FRONT.match(source)):
            match = FRONT.match(source)
            if match and not front:
                front = match[1]
                parts.append(source[match.end():])
        elif cell["cell_type"] == "markdown":
            for name, bundle in cell.get("attachments", {}).items():
                mime, data = next(iter(bundle.items()))
                src = save_image(base64.b64decode(joined(data)), mime.split("/")[1])
                source = source.replace(f"attachment:{name}", src)
            parts.append(source)
        else:
            outputs = "".join(cell_output(o, output_image) for o in cell["outputs"])
            if not source.strip() and not outputs:
                continue
            body = (code_block(source, language) if source.strip() else "") + outputs
            parts.append("```{=html}\n" + f'<div class="cell">{stash.put(body)}</div>' + "\n```")
    return front, "\n\n".join(parts)


# ---------------------------------------------------------------- the page

class Lesson:
    def __init__(self, source, site):
        self.source = source                      # "math/16_probability_intro.qmd"
        self.path = ROOT / source
        self.folder = PurePosixPath(source).parent
        self.url = str(PurePosixPath(source).with_suffix(".html"))
        self.depth = len(self.folder.parts)
        self.site = site
        self.stash = Stash()
        self.formulas = []                        # (tex, display) in the order of the tokens
        self.videos = []                          # ids, in order, once each
        self.problems = []
        self.toc = []
        self.sections = []
        self.cover = None
        self.credit = ""
        self.colab = None
        self.problem_with_links = []

        text = self.path.read_text(encoding="utf-8") if self.path.suffix != ".ipynb" else None
        if text is None:
            front, body = read_notebook(self.path, self.save_image, self.output_image, self.stash)
        else:
            match = FRONT.match(text)
            front, body = (match[1], text[match.end():]) if match else ("", text)
        self.meta = yaml.safe_load(front) or {}
        if "title" not in self.meta:
            raise ValueError(f"{source}: no title in the front matter")
        body = DATA_URI.sub(lambda m: self.save_image(base64.b64decode(m[2]), m[1]), body)
        self.html = self.build(self.pandoc(body))

    @property
    def title(self):
        return str(self.meta["title"])

    def pandoc(self, markdown):
        run = subprocess.run(
            ["pandoc", "-f", "markdown+autolink_bare_uris", "-t", "html5", "--katex", "--syntax-highlighting=none", "--wrap=preserve"],
            input=markdown.encode("utf-8"), capture_output=True, check=True)
        return run.stdout.decode("utf-8")

    # ------------------------------------------------ links and files

    def up(self):
        return "../" * self.depth

    def save_image(self, data, extension):
        name = f"_img/{hashlib.sha1(data).hexdigest()[:16]}.{extension.replace('jpeg', 'jpg').replace('svg+xml', 'svg')}"
        self.site.add_bytes(name, data)
        return self.up() + name

    def output_image(self, data, extension):
        picture = self.site.picture(self.save_image(data, extension).removeprefix(self.up()))
        size = f' width="{picture["width"]}" height="{picture["height"]}"' if "width" in picture else ""
        return f'<img src="{self.up()}{picture["src"]}" alt="" class="out-image" loading="lazy" decoding="async"{size}>'

    def resolve(self, href):
        """Repo path of a relative link, or None when it leaves the repo folder."""
        path = unquote(href.split("#")[0].split("?")[0])
        base = PurePosixPath("") if path.startswith("/") else self.folder
        parts = []
        for part in (base / path.lstrip("/")).parts:
            if part == "..":
                if not parts:
                    return None
                parts.pop()
            elif part != ".":
                parts.append(part)
        return "/".join(parts)

    def link(self, href):
        """The address a relative link has on the new site. Registers the file so that it gets copied."""
        if re.match(r"^(?:[a-z][a-z0-9+.-]*:|//|#)", href, re.I) or not href or href.startswith(self.up() + "_img/"):
            return href
        target = self.resolve(href)
        fragment = "#" + href.split("#", 1)[1] if "#" in href else ""
        if target in self.site.urls and not (target.endswith(".ipynb") and target == self.source):
            return self.up() + self.site.urls[target] + fragment
        if target and target.endswith(".html") and target in self.site.urls.values():
            return self.up() + target + fragment
        if target is None or not self.site.add_file(target):
            self.problem_with_links.append(href)
            return href
        return self.up() + target + fragment

    # ------------------------------------------------ transformations

    def build(self, markup):
        root = lxml.html.fragment_fromstring(markup, create_parent="div")
        self.math(root)
        self.junk(root)
        self.code(root)
        self.opening(root)
        self.callouts(root)
        self.link_rows(root)
        self.links(root)
        self.images(root)
        self.tables(root)
        self.headings(root)
        self.make_problems(root)
        self.pending(root)
        self.index(root)
        return inner_html(root)

    def math(self, root):
        for span in root.xpath(".//span[contains(concat(' ',@class,' '),' math ')]"):
            display = "display" in span.get("class")
            self.formulas.append((span.text_content().strip(), display))
            holder = element(f'<span class="{"math-block" if display else "math"}"></span>')
            holder.text = self.stash.put(f"\ue002{len(self.formulas) - 1}\ue003")
            replace(span, holder)

    def junk(self, root):
        for node in root.xpath(".//script[contains(@src,'homework-scripts')]"):
            drop(node)
        # The visitor counter sits at the end of nearly every page. The new site has it once, in the footer.
        for node in root.xpath(".//a[contains(@href,'flagcounter.com')]"):
            holder = node.getparent()
            drop(node)
            if holder is not root and holder.tag == "p" and not text_of(holder) and not len(holder):
                drop(holder)

    def code(self, root):
        for pre in root.xpath(".//pre[code]"):
            language = (pre.get("class") or "").split()
            text = pre.text_content()
            holder = element('<div class="cell"></div>')
            holder.text = self.stash.put(code_block(text, language[0] if language else ""))
            replace(pre, holder)

    def opening(self, root):
        """What stands above the first heading: the photo and its credit, the Colab badge."""
        for badge in root.xpath(".//a[contains(@href,'colab.research.google.com')][img]"):
            if self.colab is None:
                self.colab = badge.get("href")
                holder = badge.getparent()
                drop(badge)
                note = text_of(holder)
                if holder.tag == "p" and not note:
                    drop(holder)
                elif holder.tag == "p":
                    holder.set("class", "aside")
        for node in root:
            if node.tag in HEADINGS:
                break
            images = [node] if node.tag == "img" else node.xpath(".//img")
            if not images or node.tag not in ("p", "figure", "img"):
                continue
            src = images[0].get("src", "")
            if src.startswith(("http", "data:")) or not self.site.is_photo(self.resolve(src)):
                images[0].set("class", "comic")
                break
            self.cover = self.resolve(src)
            following = node.getnext()
            drop(images[0])
            for caption in node.xpath(".//figcaption"):
                drop(caption)
            # The credit is in the same paragraph as the photo or in the next one.
            if not text_of(node):
                drop(node)
                node = following if following is not None and following.tag == "p" and re.search("հղում|Հեղինակ", text_of(following)) else None
            if node is not None and node.tag == "p":
                for br in node.xpath(".//br"):
                    drop(br)
                self.links(node)
                self.credit = inner_html(node).strip()
                drop(node)
            break

    def callouts(self, root):
        nodes = root.xpath(".//*[self::div or self::section][contains(@class,'callout-') or @class='links' or @class='misc']")
        for div in reversed(nodes):
            names = (div.get("class") or "").split()
            kind = next((n.removeprefix("callout-") for n in names if n.startswith("callout-")), names[0])
            own = OWN_BOXES.get(kind)
            kind = "note" if own else {"caution": "warning"}.get(kind, kind)
            title = html.escape(div.get("title") or "")
            first = div[0] if len(div) and not (div.text or "").strip() else None
            anchor = div.get("id") or ""                  # pandoc moves the id of a leading heading up to the box
            if not title and first is not None and first.tag in HEADINGS:
                title, anchor = inner_html(first), first.get("id") or anchor
                drop(first)
            collapse = div.get("data-collapse") or div.get("collapse") or ("true" if own else None)
            solution = re.match(r"(?i)solution|լուծում", title.strip()) is not None
            title = title or own or CALLOUT_NAMES[kind]
            css = f"callout {'solution' if solution else kind}"
            ident = f' id="{html.escape(anchor)}"' if anchor else ""
            if collapse is not None:
                box = element(f'<details class="{css}"{ident}><summary></summary><div class="callout-body"></div></details>')
                if collapse == "false":
                    box.set("open", "")
                head, body = box[0], box[1]
            else:
                box = element(f'<aside class="{css}"{ident}><p class="callout-title"></p><div class="callout-body"></div></aside>')
                head, body = box[0], box[1]
            head.append(element(f"<span>{title}</span>"))
            body.text = div.text
            for child in list(div):
                body.append(child)
            replace(div, box)

    def video_row(self, anchor, label=None):
        href = anchor.get("href")
        ident = VIDEO.match(href)[1]
        start = START.search(href)
        known = self.site.videos.get(ident)
        # Only the channel's own videos count as lesson time, not the songs in the Random part.
        if known and ident not in self.videos:
            self.videos.append(ident)
        label = EMOJI.sub("", label or text_of(anchor)) or href
        length = f'<span class="video-time">{self.site.duration(known["seconds"])}</span>' if known else ""
        where = f' data-start="{start[1]}"' if start else ""
        return (f'<a class="video{"" if known else " other"}" href="{html.escape(href)}" data-video="{ident}"{where}>'
                f'<span class="video-still"><img src="https://i.ytimg.com/vi/{ident}/mqdefault.jpg" alt="" width="320" height="180" loading="lazy">{length}</span>'
                f'<span class="video-title">{html.escape(label)}</span></a>')

    def link_rows(self, root):
        """A list item that is only a video link becomes a player, one that is only file links becomes buttons."""
        for item in root.xpath(".//li|./p"):
            nodes = [n for n in item if n.tag != "p"] if item.tag == "li" and not (len(item) == 1 and item[0].tag == "p") else None
            holder = item if nodes is not None or item.tag == "p" else item[0]
            anchors = [a for a in holder if a.tag == "a" and a.get("href")]
            if not anchors or len(anchors) != len(holder):
                continue
            loose = (holder.text or "") + "".join(a.tail or "" for a in anchors)
            if re.sub(r"[\s·,.;|()\-]+", "", loose):
                # "📺 Տեսագրությունը (Pytest, debugging)": a recording of ours with a few words around the link.
                match = VIDEO.match(anchors[0].get("href"))
                if item.tag == "li" and len(anchors) == 1 and match and match[1] in self.site.videos and len(text_of(item)) < 140:
                    replace(item, element(f"<li class='row'>{self.video_row(anchors[0], text_of(item))}</li>"))
                continue
            videos = [a for a in anchors if VIDEO.match(a.get("href"))]
            files = [a for a in anchors if a not in videos and EMOJI.match(text_of(a))]
            if videos and len(videos) + len(files) == len(anchors):
                markup = "".join(self.video_row(a) for a in videos)
            elif files and len(files) == len(anchors):
                markup = ""
            else:
                continue
            if files:
                buttons = ""
                for a in files:
                    text = text_of(a)
                    icon = EMOJI.match(text)[1]
                    kind = next((v for k, v in RESOURCE_ICONS.items() if k in icon), "book")
                    download = " download" if a.get("download") is not None else ""
                    buttons += (f'<a class="file {kind}" href="{html.escape(self.link(a.get("href")))}"{download}>'
                                f'{html.escape(EMOJI.sub("", EMOJI.sub("", text)))}</a>')
                markup += f'<span class="files">{buttons}</span>'
            new = element(f"<{item.tag} class='row'>{markup}</{item.tag}>")
            replace(item, new)
        for lst in root.xpath(".//ul|.//ol"):
            items = [i for i in lst if i.tag == "li"]
            if items and all((i.get("class") or "") == "row" for i in items):
                lst.set("class", "rows")
                lst.set("role", "list")

    def links(self, root):
        for node in root.iter("a", "audio", "video", "source", "iframe"):
            for name in ("href", "src"):
                value = node.get(name)
                if value and "video" not in (node.get("class") or "") and "file" not in (node.get("class") or "").split():
                    node.set(name, self.link(value))
            href = node.get("href", "")
            if node.tag == "a" and href.startswith("http"):
                node.set("rel", "noopener")

    def images(self, root):
        for img in root.iter("img"):
            src = img.get("src", "")
            if "ytimg.com" in src:
                continue
            for name in ("width", "height", "style"):
                if name == "style" or "%" in img.get(name, "%"):
                    img.attrib.pop(name, None)
            if not src.startswith(("http", "data:")):
                target = src.removeprefix(self.up()) if src.startswith(self.up() + "_img/") else self.resolve(src)
                picture = self.site.picture(target) if target else None
                if picture is None:
                    self.problem_with_links.append(src)
                    continue
                img.set("src", self.up() + picture["src"])
                if picture.get("width"):
                    img.set("width", str(picture["width"]))
                    img.set("height", str(picture["height"]))
            img.set("loading", "lazy")
            alt = img.get("alt", "")
            if NO_CAPTION.fullmatch(alt):
                img.set("alt", "")
            img.attrib.pop("title", None)
        for figure in root.xpath(".//figure[figcaption]"):
            caption = figure.find("figcaption")
            if NO_CAPTION.fullmatch(text_of(caption)):
                drop(caption)

    def tables(self, root):
        for table in root.xpath(".//table"):
            box = element('<div class="table"></div>')
            replace(table, box)
            box.append(table)
            table.tail = None
            for tag in table.iter("table", "colgroup", "col"):
                tag.attrib.pop("style", None)

    def headings(self, root):
        """Each level goes one down, because the page title is the h1. Emoji get their own span."""
        for node in root.xpath(".//h1|.//h2|.//h3|.//h4|.//h5"):
            node.tag = f"h{int(node.tag[1]) + 1}"
            text = (node.text or "").removeprefix("# ")      # one page has "# # Նկարագիր"
            match = EMOJI.match(text)
            node.text = text
            if match:
                icon = element(f'<span class="icon" aria-hidden="true">{match[1]}</span>')
                node.text, icon.tail = None, text[match.end():]
                node.insert(0, icon)
            for link in node.xpath("./a[not(@href)]"):
                link.drop_tag()

    def make_problems(self, root):
        heads = root.xpath("./h4[@data-difficulty or contains(@class,'bonus')]")
        if len(heads) > 2:
            place = heads[0].getprevious()
            place = place if place is not None and place.tag == "h3" else heads[0]
            place.addprevious(element('<div class="problem-tools"></div>'))
        for head in heads:
            level = min(int(head.get("data-difficulty") or 0), 3)
            bonus = "bonus" in (head.get("class") or "")
            ident = head.get("id")
            marks = ("🎁" if bonus else "") + "🧀" * level
            box = element(f'<section class="problem" data-level="{level}"{" data-bonus" if bonus else ""}></section>')
            following = []
            node = head.getnext()
            while node is not None and node.tag not in ("h2", "h3", "h4", "hr"):
                following.append(node)
                node = node.getnext()
            solution = any("solution" in (n.get("class") or "") or n.xpath(".//*[contains(@class,'solution')]") for n in following)
            self.problems.append({"id": ident, "title": text_of(head), "level": level, "bonus": bonus, "solution": solution})
            for name in ("data-difficulty", "class"):
                head.attrib.pop(name, None)
            parent = head.getparent()
            parent.insert(parent.index(head), box)
            box.append(head)
            head.append(element(f'<span class="cheese" aria-label="{level}/3">{marks}</span>'))
            for node in following:
                box.append(node)

    def pending(self, root):
        """A section with nothing but TBD keeps its place as one quiet line."""
        for head in root.xpath("./h2|./h3"):
            node = head.getnext()
            empty = node is None or node.tag in ("h2",) or (head.tag == "h3" and node.tag == "h3")
            if empty or (node.tag == "p" and text_of(node).upper().rstrip(".") in ("TBD", "TODO")):
                after = None if empty else node.getnext()
                if not empty and after is not None and after.tag not in ("h2", "h3"):
                    continue
                if not empty:
                    drop(node)
                head.set("class", "pending")

    def index(self, root):
        """The outline for the side column, and the text of each section for the search."""
        current = {"id": "", "title": "", "text": []}
        self.sections.append(current)
        for node in root.iter():
            if not isinstance(node.tag, str):
                continue
            if node.tag in HEADINGS and node.get("id"):
                icon = node.xpath("string(./span[@class='icon'])")
                name = text_of(node).removeprefix(icon).strip()
                name = re.sub("(🎁|🧀)+$", "", name).strip()
                level = int(node.tag[1])
                if level <= 4 and "pending" not in (node.get("class") or ""):
                    in_problem = node.getparent().get("class") == "problem"
                    self.toc.append({"id": node.get("id"), "title": name, "icon": icon, "level": level, "problem": in_problem})
                current = {"id": node.get("id"), "title": name, "text": []}
                self.sections.append(current)
            elif node.tag in ("p", "li", "td", "th", "summary", "figcaption") and not node.xpath("./p"):
                current["text"].append(text_of(node))
            elif node.tag == "div" and node.get("class") == "cell" and node.text:
                code = re.search(r"<code>(.*?)</code>", self.stash.restore(node.text), re.S)
                if code:
                    current["text"].append(re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", code[1])))[:600])

    def finish(self, formula_html):
        """Called by the site once all formulas of all pages are rendered."""
        return self.settle(self.html, formula_html)

    def settle(self, text, formula_html):
        text = self.stash.restore(text)
        return re.sub("\ue002(\\d+)\ue003", lambda m: formula_html[self.formulas[int(m[1])]], text)
