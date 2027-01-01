"""The last step over the finished site: what Google and messengers read, for every lesson.

    uv run --no-project --python 3.11 --with-requirements website/requirements.txt website/tools/seo.py docs

Works on the output of both generators, Quarto (publish.yml, live) and website/build.py, because it only reads the
finished pages and _quarto.yml. About 60 s for 100 lessons, nearly all of it pictures. Writes into <folder>:

- in every lesson: a description in Armenian (title, part, topics, taken from the lesson's own headings; a
  `description:` written by hand in the lesson takes the place of the topics), the canonical address, the preview
  for shared links, a few facts for search engines, lang="hy"
- share/<lesson>.jpg: the preview picture, 1200 x 630, the cover photo with the title, or the colour of the part
- sitemap.xml with the day each lesson last changed. Lessons marked "Not finished" stay out of it

Needs the git history for the days (fetch-depth: 0 in the workflow). Why: DECISIONS #152.
"""
from __future__ import annotations

import html
import json
import logging
import re
import subprocess
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SITE = tomllib.loads((ROOT / "website/site.toml").read_text(encoding="utf-8"))
FONTS = ROOT / "website/static/fonts"
ADDRESS = SITE["address"]
Image.MAX_IMAGE_PIXELS = None  # our own photos, up to 20 MB
log = logging.getLogger("seo")

EMOJI = re.compile("[\U0001F000-\U0001FFFF\u2190-\u27BF\u2B00-\u2BFF\uFE0F\u200D\u20E3]+")
GENERIC = re.compile(r"նյութ|տնային|գործնական|տեսադաս|հղում|random|առաջադրանք|խնդիրներ|լուծում|քուիզ|աղբյուր|կոդը|նկարագիր|todo|tbd|quiz|homework|նախագիծ|bonus|լրացուցիչ|^intro$|շնորհակալ|դասախոսություն|նշումներ|բովանդակություն|չմոռանամ|հավեսոտ|էլի |"
                     r"jupyter notebook|section name|textbook|^problems|reference|resource|installation|^practical|^assignment|^project|^hw|^config$|^plan$|^motivation|^telegram$|^setup|^suicide|key features|[{}\\]", re.I)


def plain(fragment: str) -> str:
    text = html.unescape(re.sub(r"<(script|style|svg)\b.*?</\1>|<[^>]+>", "", fragment, flags=re.S))
    return re.sub(r"\s+", " ", EMOJI.sub("", text)).strip()


def lessons() -> list[dict]:
    """The pages of _quarto.yml in their order, each with its part from site.toml (matched by the emoji, as in build.py)."""
    chapters = yaml.safe_load((ROOT / "_quarto.yml").read_text(encoding="utf-8"))["book"]["chapters"]
    out = []
    for entry in chapters:
        if isinstance(entry, str):
            out.append({"source": entry, "part": None})
            continue
        part = next((p for p in SITE["parts"] if p["emoji"] in entry["part"]), None)
        if part is None:
            raise SystemExit(f"no part in site.toml for {entry['part']}")
        out += [{"source": c["file"] if isinstance(c, dict) else c, "part": part} for c in entry["chapters"]]
    for x in out:
        x["page"] = re.sub(r"\.(qmd|ipynb|md)$", ".html", x["source"])
    return out


def topics(main: str) -> list[str]:
    """What the lesson is about, in its own words: the headings, without the ones every lesson has."""
    found = [(level, plain(text)) for level, text in re.findall(r"<(h[23])\b[^>]*>(.*?)</\1>", main, re.S)]
    for level in ("h2", "h3"):
        out = []
        for lv, t in found:
            t = re.sub(r"^(?:\[[\d_]+\]|L\d+\b|\(?\d[\d.]*\)?)\s*[-–—:.]?\s*", "", t).strip(" .:։-")
            t = t.replace("–", "-").replace("—", "-")
            if lv == level and 2 < len(t) <= 46 and not GENERIC.search(t) and t.lower() not in (o.lower() for o in out):
                out.append(t)
        if len(out) > 1:
            return out
    return []


def describe(title: str, part: dict, words: list[str], unfinished: bool) -> str:
    text = f"{title}. Պատրաստվող դաս հայերենով։" if unfinished else f"{title}. Անվճար դաս հայերենով։ Բաժին՝ {part['name']}։"
    picked: list[str] = []
    for w in words:
        if len(f"{text} Թեմաները՝ {', '.join([*picked, w])}։") > 190:
            break
        picked.append(w)
    return f"{text} Թեմաները՝ {', '.join(picked)}։" if len(picked) > 1 else text


def by_hand(source: str) -> str:
    """`description:` from the head of a lesson, if somebody wrote one: better than our list of headings."""
    text = (ROOT / source).read_text(encoding="utf-8")
    if source.endswith(".ipynb"):
        text = next(("".join(c["source"]) for c in json.loads(text)["cells"] if "".join(c["source"]).startswith("---")), "")
    head = re.match(r"---\s*\n(.*?)\n---", text, re.S)
    found = re.search(r"(?m)^description:\s*(.+)$", head[1]) if head else None
    return found[1].strip().strip("\"'") if found else ""


def days() -> dict[str, str]:
    """{file: the day of the last commit that touched it}, in one walk through the history."""
    out, day = {}, ""
    raw = subprocess.run(["git", "-c", "core.quotepath=off", "log", "--format=@%cs", "--name-only", "--no-renames"], cwd=ROOT, check=True, capture_output=True).stdout.decode("utf-8")
    for line in raw.splitlines():
        if line.startswith("@"):
            day = line[1:]
        elif line:
            out.setdefault(line, day)
    return out


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def wrap(draw: ImageDraw.ImageDraw, text: str, f: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and draw.textlength(f"{line} {word}", font=f) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return [*lines, line]


def card(target: Path, title: str, part: dict | None, photo: Path | None, words: list[str]) -> None:
    colour = part["colour"] if part else "#0033a0"
    light = colour == "#f2a800"  # dark letters on the orange part
    img = Image.new("RGB", (1200, 630), colour)
    if photo:
        with Image.open(photo) as p:
            p.draft("RGB", (2400, 1260))  # a 20 MB photo is read at a fraction of its size
            img.paste(ImageOps.fit(ImageOps.exif_transpose(p).convert("RGB"), (1200, 630), Image.LANCZOS))
        shade = Image.new("L", (1, 630))
        shade.putdata([int(225 * max(0, (y - 130) / 500) ** 0.8) for y in range(630)])
        img.paste(Image.new("RGB", img.size, "#0b0b16"), mask=shade.resize(img.size))
    d = ImageDraw.Draw(img)
    ink = "#14110a" if light and not photo else "#ffffff"
    for size in range(84, 40, -4):
        f = font("head-bold.woff", size)
        lines = wrap(d, title, f, 1080)
        if len(lines) <= 3 and all(d.textlength(x, font=f) <= 1080 for x in lines):
            break
    step, small, list_font = int(size * 1.14), font("text-medium.woff2", 32), font("text-medium.woff2", 38)
    y = 514 - step * len(lines) if photo else 70
    for x in lines:
        d.text((60, y), x, font=f, fill=ink)
        y += step
    if not photo:
        for w in words[:5]:
            if y > 430:
                break
            y += 54
            d.text((60, y - 22), f"-  {w}", font=list_font, fill=ink)
    label = part["name"] if part else "Python-ից մինչև LLM-ներ"
    d.rectangle((60, 542, 60 + d.textlength(label, font=small) + 36, 594), fill="#ffffff")
    d.text((78, 568), label, font=small, fill="#14110a", anchor="lm")
    d.text((1140, 568), SITE["name"], font=font("text-bold.woff2", 32), fill=ink, anchor="rm")
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target, quality=82, optimize=True, progressive=True)


def finish(folder: Path) -> None:
    t0, dates, seen, urls, late = time.time(), days(), Counter(), [], []
    todo = lessons()
    missing = [x["page"] for x in todo if not (folder / x["page"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} lessons of _quarto.yml are not in {folder}: {missing[:5]}")
    for n, x in enumerate(todo, 1):
        file = folder / x["page"]
        text = file.read_text(encoding="utf-8")
        main = re.search(r"<main\b.*?</main>", text, re.S)
        h1 = re.search(r"<h1\b[^>]*>(.*?)</h1>", main[0] if main else text, re.S)
        if not main or not h1:
            raise SystemExit(f"{x['page']} has no <main> or no <h1>")
        home, title = x["part"] is None, re.sub(r"^\d+[a-z]?\s*[-.:]?\s+", "", plain(h1[1])).replace("–", "-").replace("—", "-")
        words, unfinished = topics(main[0]), "Not finished" in main[0]
        about = SITE["description"] if home else describe(". ".join(filter(None, [title, by_hand(x["source"])])), x["part"], [] if by_hand(x["source"]) else words, unfinished)
        url = ADDRESS + ("" if x["page"] == "index.html" else x["page"])
        photo = next((ROOT / p for p in re.findall(r'(background_photos/[^"?]+)', main[0]) if (ROOT / p).is_file()), None)
        picture = "share/" + re.sub(r"[^a-z0-9]+", "-", x["page"][:-5].lower()).strip("-") + ".jpg"
        card(folder / picture, SITE["title"] if home else title, x["part"], photo or (ROOT / SITE["default_photo"] if home else None), words)
        day = dates.get(x["source"])
        facts = {"@type": "WebSite", "name": SITE["name"], "alternateName": "Python Math & ML Course", "url": ADDRESS, "description": about, "inLanguage": "hy"} if home else {
            "@type": "LearningResource", "name": title, "description": about, "url": url, "inLanguage": "hy", "learningResourceType": "lesson", "isAccessibleForFree": True,
            "about": words[:8] or [x["part"]["name"]], "provider": {"@type": "Organization", "name": SITE["name"], "url": ADDRESS}, **({"dateModified": day} if day else {})}
        graph = [facts] if home else [facts, {"@type": "BreadcrumbList", "itemListElement": [
            {"@type": "ListItem", "position": 1, "name": SITE["name"], "item": ADDRESS}, {"@type": "ListItem", "position": 2, "name": title, "item": url}]}]
        e = lambda s: html.escape(s, quote=True)
        head = (f'<meta name="description" content="{e(about)}">\n<link rel="canonical" href="{e(url)}">\n'
                f'<meta property="og:type" content="website">\n<meta property="og:site_name" content="{e(SITE["name"])}">\n<meta property="og:locale" content="hy_AM">\n'
                f'<meta property="og:title" content="{e(SITE["title"] if home else title)}">\n<meta property="og:description" content="{e(about)}">\n<meta property="og:url" content="{e(url)}">\n'
                f'<meta property="og:image" content="{e(ADDRESS + picture)}">\n<meta property="og:image:width" content="1200">\n<meta property="og:image:height" content="630">\n<meta name="twitter:card" content="summary_large_image">\n'
                f'<script type="application/ld+json">{json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=False).replace("<", chr(92) + "u003c")}</script>\n')
        # ours replaces whatever a generator wrote, so running twice changes nothing
        top, rest = text.split("</head>", 1)
        top = re.sub(r'[ \t]*<meta (?:name="(?:description|twitter:[^"]*)"|property="og:[^"]*")[^>]*>\n?|[ \t]*<link rel="canonical"[^>]*>\n?|<script type="application/ld\+json">.*?</script>\n?', "", top, flags=re.S)
        top = re.sub(r'(<html\b[^>]*?)((?:\s(?:xml:)?lang="[^"]*")+)', r'\1 lang="hy"', top, count=1)
        file.write_text(f"{top}{head}</head>{rest}", encoding="utf-8", newline="")
        seen[about] += 1
        if unfinished:
            late.append(x["page"])
        else:
            urls.append(f"<url><loc>{e(url)}</loc>{f'<lastmod>{day}</lastmod>' if day else ''}</url>")
        if n % 20 == 0:
            log.info(f"{n}/{len(todo)}, {time.time() - t0:.0f}s elapsed, ~{(time.time() - t0) / n * (len(todo) - n):.0f}s left")
    (folder / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "\n".join(urls) + "\n</urlset>\n", encoding="utf-8", newline="\n")
    for about, k in seen.items():
        if k > 1:
            log.warning(f"{k} lessons share a description: {about}")
    log.info(f"{len(todo)} lessons, {len(urls)} in the sitemap, {len(late)} unfinished left out, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "logs/seo.log", encoding="utf-8")])
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        raise SystemExit(__doc__)
    finish(Path(sys.argv[1]).resolve())
