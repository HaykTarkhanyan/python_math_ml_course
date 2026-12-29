"""Builds the course website from the lessons, without Quarto.

    ./ma/.venv/Scripts/python.exe website/build.py            # everything, into website/_site
    ./ma/.venv/Scripts/python.exe website/build.py --serve    # the same, then http://127.0.0.1:8791

The first build takes about a minute, because it shrinks the photos; after that ~15 s (images are kept in website/.cache).
Needs pandoc and node on PATH. A formula that KaTeX cannot read, a missing file behind a link, or a changed layout
of index.qmd stops the build with the list of what is wrong.
"""
import argparse
import hashlib
import inspect
import json
import logging
import pickle
import posixpath
import random
import re
import shutil
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
import lxml.html
import pygments
import yaml
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from content import EMOJI, REPO, ROOT, Lesson, inner_html, text_of  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
WORKERS = 4                       # pandoc and Pillow both run outside Python's lock; four leave the laptop usable
PICTURE_LIMIT = 300_000           # bytes: a bigger picture gets a smaller copy
Image.MAX_IMAGE_PIXELS = 300_000_000

log = logging.getLogger("website")


def slim(path, target, width, height=None, quality=78):
    """A smaller copy of a picture. Cropped to the middle when a height is given."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as picture:
        picture.draft("RGB", (width, width))              # lets the JPEG decoder skip most of a 20 MB photo
        picture = ImageOps.exif_transpose(picture)
        picture = picture.convert("RGBA" if "A" in picture.getbands() or "transparency" in picture.info else "RGB")
        if height:
            picture = ImageOps.fit(picture.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
        elif picture.width > width:
            picture = picture.resize((width, round(picture.height * width / picture.width)), Image.Resampling.LANCZOS)
        part = target.with_name(target.stem + ".part" + target.suffix)
        picture.save(part, quality=quality)
    part.replace(target)


def oklab(colour):
    linear = [(c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4) for c in (int(colour[k:k + 2], 16) / 255 for k in (1, 3, 5))]
    l, m, s = (sum(a * b for a, b in zip(row, linear)) ** (1 / 3) for row in (
        (.4122214708, .5363325363, .0514459929), (.2119034982, .6806995451, .1073969566), (.0883024619, .2817188376, .6299787005)))
    return (.2104542553 * l + .7936177850 * m - .0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + .4505937099 * s,
            .0259040371 * l + .7827717662 * m - .8086757660 * s)


def tool_version(name):
    return subprocess.run([name, "--version"], capture_output=True, check=True).stdout.splitlines()[0]


def print_of(path):
    """Size and time of a file: enough to see that a picture was replaced, without reading 200 MB of photos."""
    stat = path.stat()
    return f"{stat.st_size}-{stat.st_mtime_ns}"


class Site:
    def __init__(self, out):
        self.out = out
        self.config = tomllib.loads((HERE / "site.toml").read_text(encoding="utf-8"))
        self.videos = json.loads((HERE / "data/videos.json").read_text(encoding="utf-8"))
        listed = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files"], cwd=ROOT, capture_output=True, check=True)
        self.tracked = set(listed.stdout.decode("utf-8").splitlines())
        self.files, self.made, self.written = set(), {}, set()
        self.parts = self.read_parts()
        self.common = hashlib.sha1(b"".join(p.read_bytes() for p in (HERE / "content.py", HERE / "data/videos.json",
                                   ROOT / "_quarto.yml")) + listed.stdout
                                   + repr([self.config["photo_folders"], pygments.__version__, tool_version("pandoc")]).encode()
                                   + "".join(map(inspect.getsource, (slim, Site.picture, Site.add_file, Site.is_photo, Site.duration))).encode()).digest()
        self.sources = [s for p in self.parts for s in p["sources"]]
        self.urls = {s: str(Path(s).with_suffix(".html").as_posix()) for s in self.sources} | {"index.qmd": "index.html"}

    # ------------------------------------------------ what the lessons ask for

    @staticmethod
    def duration(seconds):
        hours, minutes = divmod(round(seconds / 60), 60)
        return f"{hours} ժ {minutes:02d} ր" if hours else f"{max(minutes, 1)} ր"

    def add_bytes(self, name, data):
        self.made[name] = data

    def add_file(self, path):
        if path not in self.tracked:
            return False
        self.files.add(path)
        return True

    def is_photo(self, path):
        return path is not None and path in self.tracked and Path(path).parent.name in self.config["photo_folders"]

    def cached(self, path, label, suffix):
        key = hashlib.sha1(f"{path}|{print_of(ROOT / path)}|{label}".encode()).hexdigest()[:16]
        return CACHE / f"{key}{suffix}"

    def picture(self, path):
        """Where a picture inside a lesson is served from, and its size, so that the text does not jump."""
        if path in self.made:
            data = self.made[path]
            if path.endswith(".svg"):
                return {"src": path}
            source = CACHE / "embedded" / Path(path).name
            if not source.exists():
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(data)
            size, name = len(data), Path(path).stem
        elif path in self.tracked:
            source = ROOT / path
            name = hashlib.sha1(f"{path}|{print_of(source)}".encode()).hexdigest()[:16]
            size = source.stat().st_size
        else:
            return None
        if path.endswith((".svg", ".gif")) or size <= PICTURE_LIMIT:
            if path in self.tracked:
                self.files.add(path)
            if path.endswith(".svg"):
                return {"src": path}
            with Image.open(source) as image:
                width, height = ImageOps.exif_transpose(image).size if not path.endswith(".gif") else image.size
            return {"src": path, "width": width, "height": height}
        small = CACHE / f"{name}_{size}_1400.webp"
        slim(source, small, 1400)
        self.made.pop(path, None)
        self.made[f"_img/{small.name}"] = small
        with Image.open(small) as image:
            return {"src": f"_img/{small.name}", "width": image.width, "height": image.height}

    def cover(self, path):
        """The sizes of a photo. The big one is made from the original, the others from the big one, so it is decoded once."""
        result, source = {}, ROOT / path
        for label, width, height, suffix in (("large", 1800, None, ".webp"), ("small", 900, None, ".webp"), ("card", 480, 300, ".webp"),
                                             ("thumb", 176, 110, ".webp"), ("share", 1200, 630, ".jpg")):
            target = self.cached(path, label, suffix)
            slim(source, target, width, height, quality=80 if label == "large" else 78)
            source = self.cached(path, "large", ".webp")
            name = f"_img/{Path(path).stem}_{label}{suffix}"
            self.made[name] = target
            result[label] = name
        return result

    # ------------------------------------------------ course data

    def read_parts(self):
        config = yaml.safe_load((ROOT / "_quarto.yml").read_text(encoding="utf-8"))
        known = {p["emoji"]: p for p in self.config["parts"]}
        parts = []
        for chapter in config["book"]["chapters"]:
            if isinstance(chapter, str):
                continue
            emoji = EMOJI.match(chapter["part"])[1]
            if emoji not in known:
                raise KeyError(f"site.toml has no part for {chapter['part']!r} of _quarto.yml")
            parts.append(dict(known[emoji], sources=[c["file"] for c in chapter["chapters"]], lessons=[]))
        return parts

    def convert(self):
        """All lessons. The ones on the disk are used again when nothing they depend on has changed: their text, the
        converter, the list of lessons, the video lengths, the tracked files, their pictures, pandoc and Pygments."""
        keep, old = {}, []
        for source in self.sources:
            key = hashlib.sha1(self.common + (ROOT / source).read_bytes()).hexdigest()
            store = CACHE / "lessons" / f"{source.replace('/', '__')}.pickle"
            saved = pickle.loads(store.read_bytes()) if store.exists() else None
            if saved and saved["key"] == key and all(print_of(ROOT / f) == was for f, was in saved["pictures"].items()):
                keep[source] = saved
            else:
                old.append((source, key, store))
        if old:
            log.info(f"{len(old)} lessons to convert")
            with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=(self.out,)) as pool:
                for n, (source, saved) in enumerate(pool.map(convert_one, old), 1):
                    keep[source] = saved
                    if n % 20 == 0:
                        log.info(f"{n}/{len(old)}")
        for source in self.sources:
            self.files |= keep[source]["files"]
            self.made |= keep[source]["made"]
        return {source: keep[source]["lesson"] for source in self.sources}

    def read_lessons(self):
        lessons = self.convert()
        with ThreadPoolExecutor(WORKERS) as pool:
            covers = dict(zip(lessons, pool.map(lambda x: self.cover(x.cover) if x.cover else None, lessons.values())))
        counted = set()                          # a video linked on several pages is the time of the first one only
        for part in self.parts:
            for source in part["sources"]:
                x = lessons[source]
                x.videos = [v for v in x.videos if v not in counted]
                counted.update(x.videos)
                number = re.match(r"^(\d+\w?)\s+(.*)$", x.title)
                x.number, x.name = (number[1], number[2]) if number else ("", x.title)
                x.part = part
                x.photo = covers[source]
                x.seconds = sum(self.videos[v]["seconds"] for v in x.videos)
                x.length = self.duration(x.seconds) if x.seconds else ""
                x.taught = bool(x.videos) and not part.get("planned")
                part["lessons"].append(x)
            part["seconds"] = sum(x.seconds for x in part["lessons"])
            part["problems"] = sum(len(x.problems) for x in part["lessons"])
        self.lessons = list(lessons.values())
        taught = [x for x in self.lessons if x.taught]
        self.newest = taught[-1]
        for before, after in zip([None, *self.lessons], [*self.lessons, None]):
            if before is not None:
                before.next = after
            if after is not None:
                after.previous = before

    def render_formulas(self):
        """All formulas of all pages in one node process."""
        store = CACHE / "formulas.pickle"
        version = hashlib.sha1((HERE / "tools/katex.min.js").read_bytes() + (HERE / "tools/katex_render.js").read_bytes()).hexdigest()
        saved = pickle.loads(store.read_bytes()) if store.exists() else {}
        self.formulas, broken = saved.get(version, {}), {}
        unique = list(({f for x in self.lessons for f in x.formulas} | set(self.home.formulas)) - set(self.formulas))
        run = subprocess.run(["node", str(HERE / "tools/katex_render.js")], input=json.dumps(unique).encode("utf-8"),
                             capture_output=True, check=True)
        results = json.loads(run.stdout.decode("utf-8"))
        for formula, result in zip(unique, results):
            if "error" in result:
                broken[formula] = result["error"]
            else:
                self.formulas[formula] = result["html"]
        CACHE.mkdir(exist_ok=True)
        store.write_bytes(pickle.dumps({version: self.formulas}))
        return [f"{x.source}: {broken[f]}" for x in [*self.lessons, self.home] for f in x.formulas if f in broken]

    def read_home(self):
        """The instructor's own texts for the home page stay in index.qmd; here they are only taken apart."""
        self.home = Lesson("index.qmd", self)
        root = lxml.html.fragment_fromstring(self.home.html, create_parent="div")
        welcome = root.find("aside")
        if welcome is None:
            raise ValueError("index.qmd: the welcome box (::: {.callout-tip}) is gone")
        blocks, key = {}, None
        for node in welcome.xpath("./div[@class='callout-body']/*"):
            if node.tag == "h5":
                icon = node.xpath("string(./span[@class='icon'])")
                key = icon.replace("\ufe0f", "")
                blocks[key] = {"title": text_of(node).removeprefix(icon).strip(), "id": node.get("id"), "nodes": []}
            elif key:
                blocks[key]["nodes"].append(node)
        missing = [k for k in ("🔗", "📚", "📅", "❓") if k not in blocks]
        if missing:
            raise ValueError(f"index.qmd: no section with {' '.join(missing)} in the welcome box, the home page shows them")
        for block in blocks.values():
            block["html"] = "".join(lxml.html.tostring(n, encoding="unicode") for n in block["nodes"])
        # "**🐍 Python (պրծ):**" is followed by "Ներառում է՝ ...": state and description of a part.
        status, key = {}, None
        for node in lxml.html.fragment_fromstring(blocks["📚"]["html"], create_parent="div").iter("strong", "li"):
            text = text_of(node)
            match = re.match(r"^(\S+?)\ufe0f?\s+(.+?)\s*\((.+)\)\s*[:։.]?$", text)
            if match and EMOJI.match(match[1]):
                key = match[1]
                status[key] = {"state": match[3], "text": ""}
            elif key and node.tag == "li" and not node.xpath(".//strong[contains(.,'(')]") and not status[key]["text"]:
                status[key]["text"] = inner_html(node)
        for part in self.parts:
            if "status" in part:
                if part["status"] not in status:
                    raise ValueError(f"index.qmd: the status list has no item with {part['status']}")
                part |= status[part["status"]]
        rest = [n for n in root if n is not welcome]
        return {"blocks": blocks, "rest": "".join(lxml.html.tostring(n, encoding="unicode") for n in rest)}

    # ------------------------------------------------ the mountains

    def sunrise(self, lessons):
        """A colour per lesson: each part has its own in the middle, neighbours blend (in OKLab, so nothing turns grey)."""
        stops = []
        for part in self.parts:
            places = [i for i, x in enumerate(lessons) if x.part is part]
            if places:
                stops.append((sum(places) / len(places), oklab(part["colour"])))
        colours = []
        for i in range(len(lessons)):
            before = max((s for s in stops if s[0] <= i), key=lambda s: s[0], default=stops[0])
            after = min((s for s in stops if s[0] > i), key=lambda s: s[0], default=stops[-1])
            share = (i - before[0]) / (after[0] - before[0]) if after[0] > before[0] else 0
            colours.append("oklab({:.3f} {:.3f} {:.3f})".format(*(a + (b - a) * share for a, b in zip(before[1], after[1]))))
        return colours

    def mountains(self, lessons, step, height, foot, sharp=0.55):
        """One peak per lesson. Its height is the length of the lesson's videos, in proportion."""
        tallest = max((x.seconds for x in lessons), default=0) or 1
        rng = random.Random(509)
        colours = self.sunrise(lessons)
        peaks = []
        for i, x in enumerate(lessons):
            h = foot + (height - foot) * x.seconds / tallest
            cx, half = step * (i + 1), max(step * 1.15, h * sharp)
            left, right = cx - half * rng.uniform(.85, 1.1), cx + half * rng.uniform(.85, 1.1)
            top = height - h

            def at(side, down, push=0.0):
                return cx + (side - cx) * down + push * half, top + h * down

            crest = [at(cx, .28, rng.uniform(.02, .1)), at(cx, .52, rng.uniform(-.1, .02)), at(cx, 1, rng.uniform(.05, .22))]
            west = [at(left, .36, rng.uniform(-.03, .05)), at(left, .7, rng.uniform(-.05, .04)), (left, height)]
            east = [at(right, .33, rng.uniform(-.05, .03)), at(right, .66, rng.uniform(-.04, .05)), (right, height)]

            def edge(down, share):                    # a point on a slope, `share` of the way to its first corner
                return cx + (down[0][0] - cx) * share, top + (down[0][1] - top) * share

            middle = at(cx, .3, .03)
            snow = [(cx, top), edge(west, .86), at(left, .19), at(left, .33, .22), middle]
            snow_shade = [(cx, top), edge(east, .8), at(right, .17), at(right, .3, -.2), middle]

            def points(p):
                return " ".join(f"{a:.1f},{b:.1f}" for a, b in p)

            peaks.append({"lesson": x, "x": round(cx, 1), "h": round(h, 1), "order": i, "colour": colours[i], "haze": round(34 * h / height),
                          "light": points([(cx, top), *west, *reversed(crest)]),
                          "outline": points([*reversed(west), (cx, top), *east]), "snow": points(snow), "snow_shade": points(snow_shade)})
        return {"peaks": sorted(peaks, key=lambda p: -p["h"]), "width": step * (len(lessons) + 1), "height": height}

    # ------------------------------------------------ writing

    def write(self, name, content):
        target = self.out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8") if isinstance(content, str) else content
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
        self.written.add(name)

    def copy(self, source, name):
        target, stat = self.out / name, source.stat()
        if not target.exists() or target.stat().st_size != stat.st_size or target.stat().st_mtime < stat.st_mtime:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        self.written.add(name)

    def search_index(self):
        pages, rows = [], []
        for i, x in enumerate(self.lessons):
            pages.append({"u": x.url, "n": x.number, "t": x.name, "p": x.part["short"], "c": x.part["colour"]})
            levels = {p["id"]: ("🎁" if p["bonus"] else "") + "🧀" * p["level"] for p in x.problems}
            rows += [[i, s["id"], s["title"], " ".join(s["text"])[:1500], levels.get(s["id"], "")]
                     for n, s in enumerate(x.sections) if n == 0 or s["title"]]        # the first one stands for the whole lesson
            rows += [[i, "", self.videos[v]["title"], "", "▶" + v] for v in x.videos]
        return json.dumps({"pages": pages, "rows": rows}, ensure_ascii=False, separators=(",", ":"))

    def build(self):
        start = time.time()
        home = self.read_home()
        self.read_lessons()
        log.info(f"{len(self.lessons)} lessons read, {time.time() - start:.0f} s")
        problems = self.render_formulas()
        for x in [*self.lessons, self.home]:
            problems += [f"{x.source}: no file behind {link}" for link in x.problem_with_links]
            for extra in x.meta.get("resources") or []:
                if not self.add_file(x.resolve(extra)):
                    problems.append(f"{x.source}: no file for the resource {extra}")
        if problems:
            for line in problems:
                log.error(line)
            raise SystemExit(f"{len(problems)} problems, nothing written")
        home["rest"] = self.home.settle(home["rest"], self.formulas)
        for block in home["blocks"].values():
            block["html"] = self.home.settle(block["html"], self.formulas)
        log.info(f"{len(self.formulas)} different formulas rendered, {time.time() - start:.0f} s")

        stamp = hashlib.sha1(b"".join(p.read_bytes() for p in sorted((HERE / "static").glob("site.*")))).hexdigest()[:8]
        env = jinja2.Environment(loader=jinja2.FileSystemLoader(HERE / "templates"), autoescape=True, trim_blocks=True,
                                 lstrip_blocks=True, undefined=jinja2.StrictUndefined)
        logo = (ROOT / "assets/metric.svg").read_text(encoding="utf-8").replace('fill="white"', 'fill="currentColor"')
        logo = logo.replace("<svg ", '<svg class="logo" role="img" aria-label="Metric Academy" ', 1)
        shared = {"site": self.config, "logo": logo, "parts": self.parts, "newest": self.newest, "stamp": stamp, "repo": REPO,
                  "duration": self.duration, "default_photo": self.cover(self.config["default_photo"])}
        main = [x for x in self.lessons if not x.part.get("planned")]
        course = self.mountains(main, step=14, height=330, foot=24)
        totals = {"lessons": len(main), "hours": round(sum(x.seconds for x in main) / 3600),
                  "problems": sum(len(x.problems) for x in main), "solutions": sum(q["solution"] for x in main for q in x.problems)}
        render = env.get_template
        self.write("index.html", render("home.html").render(**shared, up="", home=home, course=course, totals=totals, first=main[0]))
        for i, x in enumerate(self.lessons):
            first = min(max(i - 8, 0), len(self.lessons) - 17)
            around = self.mountains(self.lessons[first:first + 17], step=40, height=66, foot=13, sharp=.75)
            page = render("lesson.html").render(**shared, up=x.up(), lesson=x, body=x.finish(self.formulas), range=around)
            self.write(x.url, page)
        self.write("problems.html", render("problems.html").render(**shared, up="", totals=totals))
        self.write("404.html", render("404.html").render(**shared, up=self.config["base"]))
        self.write("search.json", self.search_index())
        self.redirects()
        address = self.config["address"]
        urls = "".join(f"<url><loc>{address}{u}</loc></url>" for u in ["", "problems.html", *(x.url for x in self.lessons)])
        self.write("sitemap.xml", f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>')

        unfinished = [n for n in self.written if n.endswith(".html") and re.search("[\ue000-\ue003]", (self.out / n).read_text(encoding="utf-8"))]
        if unfinished:
            raise SystemExit(f"a placeholder was left on {unfinished}")
        for file in (HERE / "static").rglob("*"):
            if file.is_file():
                self.copy(file, f"_ui/{file.relative_to(HERE / 'static').as_posix()}")
        for name, data in self.made.items():
            if isinstance(data, Path):
                self.copy(data, name)
            else:
                self.write(name, data)
        for path in self.files:
            self.copy(ROOT / path, path)
        # Nothing is ever deleted here. Online the folder starts empty; on the laptop files of earlier builds may stay.
        size = sum((self.out / n).stat().st_size for n in self.written)
        log.info(f"done: {len(self.written)} files, {size / 1e6:.0f} MB, {time.time() - start:.0f} s")

    def redirects(self):
        """Old addresses from the `aliases` of the lessons."""
        for x in self.lessons:
            for alias in x.meta.get("aliases") or []:
                name = x.resolve(alias)
                if name.lower() == x.url.lower() and (self.out / x.url.upper()).exists():
                    log.info(f"{name}: left out, this disk does not tell it from {x.url} (it is there when built on Linux)")
                    continue
                to = posixpath.relpath(x.url, posixpath.dirname(name))
                self.write(name, f'<!DOCTYPE html><meta charset="utf-8"><title>{to}</title><link rel="canonical" href="{to}">'
                                 f'<meta http-equiv="refresh" content="0; url={to}"><script>location.replace("{to}"+location.hash)</script>')


class Recorder(Site):
    """The site as one lesson sees it: it notes which files that lesson asked for, so that they can be kept with it."""

    def __init__(self, site):
        self.__dict__.update(site.__dict__)
        self.files, self.made, self.pictures = set(), {}, {}

    def picture(self, path):
        if path in self.tracked:
            self.pictures[path] = print_of(ROOT / path)
        return super().picture(path)


def start_worker(out):
    global worker_site
    worker_site = Site(out)


def convert_one(job):
    source, key, store = job
    view = Recorder(worker_site)
    lesson = Lesson(source, view)
    lesson.site = None
    saved = {"key": key, "lesson": lesson, "files": view.files, "made": view.made, "pictures": view.pictures}
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_bytes(pickle.dumps(saved))
    return source, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "_site")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "logs/website_build.log", encoding="utf-8")])
    out = args.out.resolve()
    Site(out).build()
    if args.serve:
        log.info(f"http://127.0.0.1:{args.port}")
        ThreadingHTTPServer.request_queue_size = 128                     # a page asks for thirty things at once
        ThreadingHTTPServer(("127.0.0.1", args.port), partial(SimpleHTTPRequestHandler, directory=str(out))).serve_forever()


if __name__ == "__main__":
    main()
