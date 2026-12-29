"""The relief: the same hills lit from the north-west and tinted like the wall maps in Swiss schools, by day and by moonlight."""
from pathlib import Path

import numpy as np
from craft import SEED, main_lessons, path, spline, spread, stop
from PIL import Image
from terrain import country, name_spots

W, H, STEP, RISE = 1600, 820, 2, .085               # RISE: how steep a minute per pixel looks
TRAIL = [(120, 690), (240, 600), (360, 680), (500, 600), (470, 445), (300, 400), (190, 275), (330, 150), (510, 185), (650, 305), (740, 480), (810, 645),
         (980, 690), (1120, 590), (1065, 430), (915, 325), (950, 170), (1120, 110), (1280, 190), (1290, 360), (1370, 510), (1500, 440), (1490, 250), (1410, 120)]
COLOURS = {"python": "#2b6cb0", "libraries": "#6a4a9c", "math": "#a8324f", "ml": "#c8501e", "llms": "#97690a", "future": "#6f7f78", "misc": "#6f7f78"}
DAY = [(0, "#a9c9b8"), (40, "#bcd2ac"), (90, "#d3dba6"), (150, "#e8dba4"), (230, "#eec79a"), (320, "#e9b596"), (430, "#f3dccb"), (560, "#ffffff")]
NIGHT = [(0, "#1d3350"), (40, "#23405c"), (90, "#2d4f68"), (150, "#3d5d76"), (230, "#566d8c"), (320, "#7683a6"), (430, "#a9b1d0"), (560, "#eef0ff")]


def tint(field, scale):
    stops = np.array([s for s, _ in scale], dtype=float)
    colours = np.array([[int(c[k:k + 2], 16) for k in (1, 3, 5)] for _, c in scale], dtype=float)
    return np.stack([np.interp(field, stops, colours[:, k]) for k in range(3)], axis=-1)


def rock(shape, rng):
    """Ridged noise in five sizes, from 0 to 1: the crests and gullies the hills are made of."""
    total, weight, size = np.zeros(shape), 0, 58
    for k in range(5):
        small = rng.uniform(0, 1, (shape[0] // size + 3, shape[1] // size + 3)).astype(np.float32)
        big = np.asarray(Image.fromarray(small).resize((small.shape[1] * size, small.shape[0] * size), Image.Resampling.BICUBIC))[:shape[0], :shape[1]]
        total += np.clip(1 - np.abs(2 * big - 1), 0, 1) ** 1.6 * .56 ** k
        weight, size = weight + .56 ** k, max(size // 2, 2)
    return total / weight


def paint(field, scale, strength, name):
    dy, dx = np.gradient(field, STEP)
    # Light from the north-west, plus a softer one from above so that no slope goes black.
    dx, dy = dx * RISE, dy * RISE
    light = (dx * .58 + dy * .58 + .82) / np.sqrt(dx ** 2 + dy ** 2 + 1)
    grain = np.random.default_rng(SEED).normal(0, .012, field.shape)
    shade = np.clip((light - .82) * strength + 1 + grain, .5, 1.26)[..., None]
    picture = tint(field, scale)
    picture = np.where(shade > 1, picture + (255 - picture) * np.clip(shade - 1, 0, 1) * 1.5, picture * shade)
    Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BICUBIC).save(Path(__file__).with_name(name), quality=84)


def data(site):
    lessons = main_lessons(site)
    at = spread(spline(TRAIL), len(lessons))
    field, _, _, tops = country(lessons, at, W, H, STEP, spread=1.12)
    crags = rock(field.shape, np.random.default_rng(SEED))
    field = field * (.5 + .85 * crags) + 95 * crags - 22
    paint(field, DAY, 1.05, "day.webp")
    paint(field, NIGHT, 1.0, "night.webp")
    line, place = path(at), {x.url: p for x, p in zip(lessons, at)}
    dots = "".join(f'<circle class="peak stop" data-url="{x.url}" cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="5"/>' for x, p in zip(lessons, at))
    parts = [p for p in site.parts if not p.get("planned") and p["id"] != "misc"]
    spots = name_spots(parts, place, W, 21, 31)
    names = "".join(f'<text x="{spots[p["id"]][0]}" y="{spots[p["id"]][1]}">{p["short"]}</text>' for p in parts)
    summit = max(tops, key=lambda t: t[2])
    art = (f'<svg class="art" viewBox="0 0 {W} {H}" aria-hidden="true"><image class="day" href="_ui/design/day.webp" width="{W}" height="{H}"/><image class="night" href="_ui/design/night.webp" width="{W}" height="{H}"/>'
           f'<g class="regions">{names}</g><path class="under" d="{line}"/><path class="trail" d="{line}"/><path class="walked" pathLength="1" d="{line}"/>{dots}'
           f'<g class="summit" transform="translate({summit[0]:.0f} {summit[1]:.0f})"><path d="M-6 4L0-7 6 4z"/><text x="11" y="5">{summit[2]}</text></g><g class="you"><circle r="15"/><circle r="6.500"/></g></svg>')
    strips = {}
    for x in site.lessons:
        px, py = place.get(x.url, at[-1])
        vx, vy = min(max(px - 450, 0), W - 900), min(max(py - 62, 0), H - 125)
        near = "".join(f'<a href="{x.up()}{y.url}" tabindex="-1"><circle class="{"now" if y is x else "peak way-point"}" data-url="{y.url}" cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{9 if y is x else 5}"/></a>'
                       for y, q in zip(lessons, at) if vx < q[0] < vx + 900 and vy < q[1] < vy + 125)
        d = x.up() + "_ui/design/"
        strips[x.url] = (f'<svg viewBox="{vx:.0f} {vy:.0f} 900 125" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><image class="day" href="{d}day.webp" width="{W}" height="{H}"/><image class="night" href="{d}night.webp" width="{W}" height="{H}"/>'
                         f'<path class="under" d="{line}"/><path class="trail" d="{line}"/>{near}</svg>')
    return {"art": art, "stops": [stop(x, *p, 6) for x, p in zip(lessons, at)], "strips": strips, "colours": COLOURS, "words": {
        "title": "Ռելիեֆ", "head": "Արահետ դեպի LLM-ներ", "unit": "կանգառ",
        "note": "Ամեն կանգառը մեկ դաս է, և որքան երկար են դրա տեսադասերը, այնքան բարձր է կողքի բլուրը։ Մուգ տեսքում քարտեզը լուսավորում է լուսինը։"}}
