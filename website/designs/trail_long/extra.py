"""The long trail: the page is the map. One scrolls along the trail past every lesson, and there is no other list."""
import math
from pathlib import Path

from craft import links, main_lessons
from terrain import country, flat_edge, lines

W, ROW, HEAD = 1800, 74, 250                            # width of the map, room for a lesson, room for the sign of a part
COLOURS = {"python": "#1f5fa8", "libraries": "#6a4a9c", "math": "#a8324f", "ml": "#c8501e", "llms": "#97690a", "future": "#6f7f78", "misc": "#6f7f78"}


def bend(y):
    """Where the trail is at this height of the page, in percent of the width."""
    return 50 + 17 * math.sin(y / 210) + 6 * math.sin(y / 83 + 1)


def data(site):
    y, spots, signs = 70, {}, {}
    for part in site.parts:
        if part["id"] == "misc":
            continue
        signs[part["id"]] = y
        y += HEAD
        for x in part["lessons"]:
            spots[x.url] = (round(bend(y), 2), y)
            y += ROW if not part.get("planned") else ROW - 14
        y += 60
    height = y + 40
    photos, last = set(), -9
    rows = [(x, *spots[x.url]) for p in site.parts if p["id"] != "misc" for x in p["lessons"]]
    for k in range(1, len(rows) - 1):
        (x, px, py), west = rows[k], rows[k][1] > 50
        side = 1 if west else -1                                         # the photo stands across the trail from the name
        clear = all((q[1] > 50) == west for q in rows[k - 1:k + 2]) and max((bend(py + d) - px) * side for d in range(-66, 67, 6)) * 11 < 38
        if x.photo and clear and k - last > 2 and not x.part.get("planned"):
            photos.add(x.url)
            last = k
    lessons = main_lessons(site)
    at = [(W / 2 + (spots[x.url][0] - 50) * 11, spots[x.url][1]) for x in lessons]
    field, xs, ys, tops = country(lessons, at, W, height, 9, spread=1.7, rolling=150)
    field = flat_edge(field, xs, ys, W, height, 2, 40)
    layers = "".join(f'<path class="h{k}" d="{d}"/>' for k, d in enumerate(lines(field, xs, ys, [20, 52, 95, 145, 205, 275, 360, 460], every=2)))
    heights = "".join(f'<path d="M{x:.0f} {v - 6:.0f}l5 9h-10z" fill="#4a2f1b"/><text x="{x + 9:.0f}" y="{v + 5:.0f}">{m}</text>' for x, v, m in tops if m > 170)
    Path(__file__).with_name("long.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}"><style>.h0{{fill:#dfe9cd}}.h1{{fill:#e8ebc4}}.h2{{fill:#f1e8b4}}.h3{{fill:#f0d99a}}.h4{{fill:#ebc682}}.h5{{fill:#e2b06d}}.h6{{fill:#cf9058}}.h7{{fill:#fff}}'
        f'path{{stroke:#9a6236;stroke-width:.8;fill-rule:evenodd}}text{{font:600 13px sans-serif;fill:#4a2f1b}}</style><rect width="{W}" height="{height}" fill="#cfe0bb"/>{layers}{heights}</svg>', encoding="utf-8")
    walk = [(bend(v), v) for v in range(0, height + 1, 7)]
    ends = spots[lessons[-1].url][1]
    trail = lambda points: "M" + "L".join(f"{a:.2f} {b}" for a, b in points)  # noqa: E731

    def draw(x, i, n, current):
        step = 1160 / n
        cx = 20 + step * (i + .5)
        cy = lambda k: 50 + 24 * math.sin(k * .9) + 8 * math.sin(k * .37)  # noqa: E731
        line = f'<path class="trail" d="M{cx - step:.1f} {cy(i - 1):.1f}Q{cx - step / 2:.1f} {(cy(i - 1) + cy(i)) / 2 - 4:.1f} {cx:.1f} {cy(i):.1f}"/>' if i else ""
        return f'{line}<circle class="{"now" if current else "stop"}" data-url="{x.url}" cx="{cx:.1f}" cy="{cy(i):.1f}" r="{10 if current else 6}"/>'

    return {"art": "", "stops": [], "spots": spots, "photos": photos, "signs": signs, "long": {"height": height, "done": trail([p for p in walk if p[1] <= ends]), "ahead": trail([p for p in walk if p[1] >= ends - 7])},
            "strips": links(site, draw, 1200, 100), "colours": COLOURS, "words": {"title": "Երկար արահետ", "head": "Արահետ դեպի LLM-ներ", "unit": "կանգառ", "note": ""}}
