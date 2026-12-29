"""Islands: every part is a country of its own in the sea, a ferry goes from one to the next, and what is planned is not charted yet."""
import math
from pathlib import Path

import numpy as np
from atlas import YOU, dots, main_parts, rectangles, strips
from craft import SEED, main_lessons, path, spline, spread, stop
from scipy.spatial import cKDTree
from terrain import country, lines, name_spots

OFF, W, H, STEP, SHORE = 300, 2100, 1800, 5, 58          # the sea reaches 300 further than the islands on every side
TRAILS = {"python": [(80, 700), (150, 590), (270, 680), (390, 640), (350, 520), (220, 480)], "libraries": [(120, 320), (90, 190), (200, 100), (330, 120), (370, 240), (250, 290)],
          "math": [(630, 250), (660, 120), (790, 80), (900, 170), (840, 300), (710, 380), (660, 520), (710, 680), (850, 740), (960, 650), (910, 520), (810, 470)],
          "ml": [(1220, 740), (1170, 610), (1250, 510), (1380, 530), (1430, 650), (1340, 720)], "llms": [(1210, 300), (1190, 190), (1280, 110), (1390, 150), (1410, 260)]}
COLOURS = {"python": "#1f5fa8", "libraries": "#6a4a9c", "math": "#a8324f", "ml": "#c8501e", "llms": "#97690a", "future": "#4d6f86", "misc": "#6f7f78"}
SEA = ["#a9cfdd", "#b7d8e3", "#c6e1e9", "#d6eaef"]


def smooth(shape, rng, size):
    """Soft noise from -1 to 1, so that no coast is a perfect curve."""
    rows, columns = np.arange(shape[0]) / size, np.arange(shape[1]) / size
    grid = rng.uniform(-1, 1, (int(rows[-1]) + 2, int(columns[-1]) + 2))
    i, j = rows.astype(int), columns.astype(int)
    a, b = rows - i, columns - j
    a, b = (a * a * (3 - 2 * a))[:, None], b * b * (3 - 2 * b)
    return (1 - a) * ((1 - b) * grid[i][:, j] + b * grid[i][:, j + 1]) + a * ((1 - b) * grid[i + 1][:, j] + b * grid[i + 1][:, j + 1])


def data(site):
    rng = np.random.default_rng(SEED)
    lessons, parts = main_lessons(site), main_parts(site)
    ways = {p["id"]: spline(TRAILS[p["id"]]) for p in parts}
    place = {x.url: q for p in parts for x, q in zip(p["lessons"], spread(ways[p["id"]], len(p["lessons"])))}
    at = [place[x.url] for x in lessons]
    hills, xs, ys, tops = country(lessons, [(x + OFF, y + OFF) for x, y in at], W, H, STEP, spread=.92, rolling=0)
    away = np.stack([cKDTree([(x + OFF, y + OFF) for x, y in ways[p["id"]]]).query(np.stack([xs.ravel(), ys.ravel()], axis=1))[0].reshape(xs.shape) for p in parts])
    owner = away.argmin(axis=0)
    ground = 60 - 60 * away.min(axis=0) / SHORE + 13 * smooth(xs.shape, rng, 9) + 8 * smooth(xs.shape, rng, 4) + hills
    ground[[0, -1], :] = ground[:, [0, -1]] = -999
    shift = lambda layers: [f'<path class="{c}" d="{d}"/>' for c, d in layers]  # noqa: E731
    sea = "".join(shift([(f"s{k}", d) for k, d in enumerate(lines(ground, xs, ys, [-150, -100, -58, -24]))]))
    islands = ""
    for k, p in enumerate(parts):
        own = np.where(owner == k, ground, -999)
        islands += f'<g class="island" data-part="{p["id"]}" style="--c:{COLOURS[p["id"]]}">' + "".join(shift([(f"h{n}", d) for n, d in enumerate(lines(own, xs, ys, [0, 28, 62, 105, 160, 230, 320, 440]))])) + "</g>"
    heights = "".join(f'<path class="top" d="M{x:.0f} {y - 5:.0f}l4.500 8h-9z"/><text x="{x + 7:.0f}" y="{y + 4:.0f}">{m}</text>' for x, y, m in tops if m > 250)
    # The ferries, and the uncharted islets with a sea dragon.
    ferries = ""
    for a, b in zip(parts, parts[1:]):
        (x0, y0), (x1, y1) = place[a["lessons"][-1].url], place[b["lessons"][0].url]
        bow = 46 * (1 if x1 - x0 > 60 else -1)
        ferries += f"M{x0:.0f} {y0:.0f}Q{(x0 + x1) / 2 + (y1 - y0) / 6:.0f} {(y0 + y1) / 2 + bow:.0f} {x1:.0f} {y1:.0f}"
    planned = next(p for p in site.parts if p["id"] == "future")
    islets, later = "", []
    for i, x in enumerate(planned["lessons"]):
        cx, cy = 790 + (i % 6) * 118 + 26 * math.sin(i * 2.1), 960 + (i // 6) * 92 + 16 * math.cos(i * 1.7)
        blob = spline([(cx + math.cos(a) * r, cy + math.sin(a) * r * .8) for a, r in ((k * math.pi / 4, 22 + 7 * math.sin(k * 1.9 + i)) for k in range(9))], 6)
        islets += f'<g class="stop" data-url="{x.url}"><path class="unknown" d="{path(blob[:-6], close=True)}"/><text x="{cx:.0f}" y="{cy + 7:.0f}">?</text></g>'
        later.append((x, cx, cy))
    dragon = '<g class="dragon" transform="translate(470 960) scale(1.45)"><path d="M0 40c6-40 44-40 50 0M66 40c6-34 40-34 46 0M126 40c5-26 30-26 35 0"/><path d="M-14 40C-22 6-34-22-62-20c-16 1-22 12-14 18 8 5 20 0 28 6 10 8 10 24 12 36M-66-20l4-13 7 11M-88 2l-13 5 13 2"/><circle cx="-62" cy="-11" r="2.600"/></g><text class="beware" x="505" y="1072">Այստեղ վիշապներ կան</text>'
    rose = '<g class="rose" transform="translate(160 980)"><circle r="34"/><path d="M0-46L7-7 46 0 7 7 0 46-7 7-46 0-7-7z"/><text y="-54">N</text></g>'
    style = (f"<style>.s0{{fill:{SEA[0]}}}.s1{{fill:{SEA[1]}}}.s2{{fill:{SEA[2]}}}.s3{{fill:{SEA[3]}}}.h0{{fill:#f3ecc8}}.h1{{fill:#dbe6b8}}.h2{{fill:#c9dba2}}.h3{{fill:#e6d99c}}.h4{{fill:#e2bf7e}}.h5{{fill:#d09d60}}.h6{{fill:#b87b49}}.h7{{fill:#fff}}"
             ".sea path{stroke:#6fa5ba;stroke-width:.7;fill-rule:evenodd}.island path{stroke:#9a6236;stroke-width:.6;fill-rule:evenodd}.island .h0{stroke:#2e6076;stroke-width:1.8}.heights path{fill:#4a2f1b}.heights text{font:600 10.500px sans-serif;fill:#4a2f1b}</style>")
    base = f'<rect x="-2600" y="-2600" width="7000" height="6000" class="deep" fill="#9cc6d6"/><g transform="translate({-OFF} {-OFF})"><g class="sea">{sea}</g>{islands}<g class="heights">{heights}</g></g>'
    walk = "".join(path([place[x.url] for x in p["lessons"]]) for p in parts)
    way = f'<path class="ferry" d="{ferries}"/><path class="under" d="{walk}"/><path class="trail" d="{walk}"/>'
    Path(__file__).with_name("map.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-OFF} {-OFF} {W} {H}" width="{W}" height="{H}">{style}{base}</svg>', encoding="utf-8")
    spots = name_spots(parts, place, 1500, 25, 30)
    names = "".join(f'<text data-part="{p["id"]}" x="{spots[p["id"]][0]}" y="{spots[p["id"]][1]}">{p["short"]}</text>' for p in parts) + f'<text data-part="future" class="later" x="1085" y="1142">{planned["name"]}</text>'
    legs = "".join(f'<path class="peak leg" data-url="{y.url}" d="{path([place[x.url], place[y.url]])}"/>' for p in parts for x, y in zip(p["lessons"], p["lessons"][1:]))
    regions = rectangles(parts, place, (74, 58))
    regions |= {"future": [740, 890, 720, 270], "*": [0, 0, 1510, 1160]}
    art = f'<svg class="art far" viewBox="0 0 1700 900" aria-hidden="true">{style}{base}{rose}<g class="uncharted" data-part="future">{islets.replace(chr(34) + "stop" + chr(34), chr(34) + "peak stop" + chr(34))}{dragon}</g>{way}{legs}<g class="regions">{names}</g>{dots(lessons, at)}{YOU}</svg>'
    return {"art": art, "stops": [stop(x, *place[x.url], 6) for x in lessons] + [stop(x, cx, cy, 22) for x, cx, cy in later], "regions": regions, "look": {"side": "left", "names": True, "flight": False, "reach": 130}, "colours": COLOURS,
            "strips": strips(site, lessons, at, lambda up: f'<image href="{up}map.svg" x="{-OFF}" y="{-OFF}" width="{W}" height="{H}"/>', way),
            "words": {"title": "Կղզիներ", "head": "Հինգ կղզի, մեկ ճանապարհ", "whole": "Ամբողջ քարտեզը", "unit": "կանգառ", "note": "Ամեն կղզին դասընթացի մի մաս է։ Ընտրեք կղզին, և քարտեզը կմոտենա։"}}
