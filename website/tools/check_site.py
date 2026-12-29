"""Checks the built site offline: every internal link, picture and #anchor leads somewhere, case included. ~20 s, only reads.

    ./ma/.venv/Scripts/python.exe website/tools/check_site.py [folder]

Exit code 1 when something is broken. External links: non_essential/check_links.py --live.
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import lxml.html

ROOT = Path(__file__).resolve().parents[2]


def read(job):
    folder, name = job
    tree = lxml.html.fromstring((folder / name).read_text(encoding="utf-8"))
    refresh = [v.split("url=", 1)[1] for v in tree.xpath("//meta[@http-equiv='refresh']/@content")]
    targets = {unquote(v) for v in [*tree.xpath("//@href|//@src|//@data-url"), *refresh] if not re.match(r"(?i)[a-z][a-z0-9+.-]*:|//", v)}
    for sizes in tree.xpath("//@srcset"):
        targets |= {unquote(part.split()[0]) for part in sizes.split(",")}
    return name, set(tree.xpath("//@id")), targets


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "website/_site"
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    # Notebooks exported to HTML and the like are files of the course, not pages of this site.
    pages = [f for f in files if f.endswith(".html") and re.search('_ui/site.css|http-equiv="refresh"', (folder / f).read_text(encoding="utf-8"))]
    with ProcessPoolExecutor(4) as pool:
        found = {name: (ids, targets) for name, ids, targets in pool.map(read, [(folder, p) for p in pages], chunksize=8)}
    broken, checked = [], 0
    for name, (_, targets) in found.items():
        for target in targets:
            path, _, anchor = target.partition("#")
            path = path.split("?")[0].removeprefix("/python_math_ml_course/") if name == "404.html" else path.split("?")[0]
            parts = []
            in_root = name == "404.html" or target in ("",) or (path in files and path.endswith(".html") and "/" in path)
            for part in ((() if in_root else PurePosixPath(name).parent.parts) + PurePosixPath(path).parts) if path else PurePosixPath(name).parts:
                if part == "..":
                    parts = parts[:-1]
                elif part != ".":
                    parts.append(part)
            full = "/".join(parts) or "index.html"
            checked += 1
            if full not in files:
                broken.append(f"{name}: no file {target}")
            elif anchor and full in found and anchor not in found[full][0]:
                broken.append(f"{name}: no place {target}")
    for line in sorted(broken):
        print(line)
    print(f"{len(pages)} pages, {checked} links, {len(broken)} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
