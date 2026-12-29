"""Design proposals for the site, each with all real lessons, to click through and choose from.

    ./ma/.venv/Scripts/python.exe website/designs/preview.py            # builds them, ~30 s
    ./ma/.venv/Scripts/python.exe website/designs/preview.py --serve    # the same, then http://127.0.0.1:8792/metro/

A design is a folder here: `design.css` on top of the usual site.css, templates that replace the usual ones, and
`extra.py` with `data(site)` when it needs numbers of its own. Pages go to website/_designs/<name>/; pictures, slides and
the rest come from website/_site/, so build that first. The designs that are not chosen get deleted.
"""
import argparse
import functools
import importlib.util
import logging
import shutil
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "common")]
from build import REPO, ROOT, Site  # noqa: E402

OUT = HERE.parent / "_designs"
log = logging.getLogger("designs")


def designs():
    return sorted(p.name for p in HERE.iterdir() if (p / "design.css").exists())


def build(names):
    site = Site(HERE.parent / "_site")
    home = site.read_home()
    site.read_lessons()
    broken = site.render_formulas()
    if broken:
        raise SystemExit("\n".join(broken))
    main = [x for x in site.lessons if not x.part.get("planned")]
    totals = {"lessons": len(main), "hours": round(sum(x.seconds for x in main) / 3600), "problems": sum(len(x.problems) for x in main),
              "solutions": sum(q["solution"] for x in main for q in x.problems)}
    logo = (ROOT / "assets/metric.svg").read_text(encoding="utf-8").replace('fill="white"', 'fill="currentColor"')
    logo = logo.replace("<svg ", '<svg class="logo" role="img" aria-label="Metric Academy" ', 1)
    for name in names:
        env = jinja2.Environment(loader=jinja2.ChoiceLoader([
            jinja2.FileSystemLoader([HERE / name, HERE.parent / "templates"]), jinja2.PrefixLoader({"main": jinja2.FileSystemLoader(HERE.parent / "templates"), "designs": jinja2.FileSystemLoader(HERE)})]), autoescape=True,
                                 trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
        shared = {"site": site.config, "logo": logo, "parts": site.parts, "newest": site.newest, "stamp": name, "repo": REPO, "totals": totals,
                  "duration": site.duration, "default_photo": site.cover(site.config["default_photo"]), "first": main[0], "home": home,
                  "main": main, "site_videos": site.videos, "course": site.mountains(main, step=14, height=330, foot=24)}
        if (HERE / name / "extra.py").exists():
            spec = importlib.util.spec_from_file_location(f"{name}_extra", HERE / name / "extra.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            shared |= module.data(site)
            if "art" in shared and not all((HERE / name / t).exists() for t in ("home.html", "lesson.html")):
                raise SystemExit(f"{name}: draws a picture but has no home.html or lesson.html to show it")

        def write(path, up, template, **more):
            page = env.get_template(template).render(**shared, up=up, **more)
            page = page.replace("</head>", f'<link rel="stylesheet" href="{up}_ui/design/design.css">\n</head>', 1).replace("<body ", f'<body data-design="{name}" ', 1)
            target = OUT / name / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(page, encoding="utf-8")

        write("index.html", "", "home.html")
        write("problems.html", "", "problems.html")
        for i, x in enumerate(site.lessons):
            first = min(max(i - 8, 0), len(site.lessons) - 17)
            write(x.url, x.up(), "lesson.html", lesson=x, body=x.finish(site.formulas),
                  range=site.mountains(site.lessons[first:first + 17], step=40, height=66, foot=13, sharp=.75))
        for file in (HERE / "common").iterdir():
            if file.suffix in (".css", ".woff2"):
                (OUT / name / "_ui/design").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, OUT / name / "_ui/design" / file.name)
        for file in (HERE / name).iterdir():
            if file.suffix in (".css", ".woff", ".woff2", ".js", ".svg", ".webp"):
                (OUT / name / "_ui/design").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, OUT / name / "_ui/design" / file.name)
        log.info(f"{name}: {len(site.lessons) + 2} pages")


class Overlay(SimpleHTTPRequestHandler):
    """/metro/python/01_intro.html comes from _designs/metro when it is there, everything else from _site."""

    def translate_path(self, path):
        clean = Path(super().translate_path(path))
        try:
            name, *rest = clean.relative_to(self.directory).parts
        except ValueError:
            return str(clean)
        own = OUT / name / Path(*rest)
        own = own / "index.html" if own.is_dir() else own
        return str(own if own.exists() else HERE.parent / "_site" / Path(*rest))

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=designs())
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--only-serve", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.only_serve:
        build(args.names or designs())
    if args.serve or args.only_serve:
        log.info("  ".join(f"http://127.0.0.1:8792/{n}/" for n in designs()))
        ThreadingHTTPServer.request_queue_size = 128                     # a page asks for thirty things at once
        ThreadingHTTPServer(("127.0.0.1", 8792), functools.partial(Overlay, directory=str(OUT))).serve_forever()


if __name__ == "__main__":
    main()
