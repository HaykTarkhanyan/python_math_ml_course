"""A slab of cheese. Every lesson is a hole, bigger when its videos are longer, and a mouse sits in yours.
In this course cheese has always been the measure: 🧀 is how hard a problem is."""
import math

from craft import dice, links, main_lessons, path, stop

W, H = 1400, 640
COLOURS = {"python": "#1c5fb0", "libraries": "#6b3fa0", "math": "#c22f4b", "ml": "#d3481c", "llms": "#0e7c66", "future": "#7d7a68", "misc": "#7d7a68"}
MOUSE = ('<path class="tail" d="M16 16q22 8 20-12"/><circle class="ear" cx="-13" cy="-15" r="10.500"/><circle class="ear" cx="13" cy="-15" r="10.500"/><circle class="in" cx="-13" cy="-15" r="5.500"/><circle class="in" cx="13" cy="-15" r="5.500"/>'
         '<path class="face" d="M-19-2C-19-18 19-18 19-2 19 11 7 21 0 21S-19 11-19-2z"/><circle class="eye" cx="-7" cy="-1" r="2.600"/><circle class="eye" cx="7" cy="-1" r="2.600"/><circle class="nose" cy="11" r="3.200"/><path class="hair" d="M-6 12h-15M-6 14l-13 5M6 12h15M6 14l13 5"/>')


def hole(x, y, r):
    return (f'<circle class="deep" cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/><path class="lit" d="M{x - r * .86:.1f} {y + r * .5:.1f}A{r:.1f} {r:.1f} 0 0 0 {x + r * .86:.1f} {y + r * .5:.1f}'
            f'A{r * 1.25:.1f} {r * 1.25:.1f} 0 0 1 {x - r * .86:.1f} {y + r * .5:.1f}z"/>')


def data(site):
    lessons, rng = main_lessons(site), dice()
    size = lambda x: 9 + 1.02 * (x.seconds / 60) ** .5  # noqa: E731
    # The holes follow one another along four winding rows, turning at the ends like a mouse would.
    rows, gap, wide = 4, 7, W - 190
    total = sum(2 * size(x) + gap for x in lessons)
    at, walked = [], 0
    for x in lessons:
        r = size(x)
        d = (walked + r) / total * rows
        walked += 2 * r + gap
        row = min(int(d), rows - 1)
        t = d - row
        px = 95 + wide * (t if row % 2 == 0 else 1 - t)
        at.append((px, 108 + row * 132 + 24 * math.sin(px / 88 + row * 1.7)))
    edge = [(26 + 9 * math.sin(k * 1.3), 30 + (H - 104) * k / 14) for k in range(15)]
    top = [(26 + (W - 52) * k / 40, 26 + 6 * math.sin(k * .9)) for k in range(1, 40)]
    right = [(W - 26 + 7 * math.sin(k * 1.7), 30 + (H - 104) * k / 14) for k in range(15)]
    bottom = [(W - 26 - (W - 52) * k / 40, H - 74 + 7 * math.sin(k * .8)) for k in range(1, 40)]
    slab = path([*edge[::-1], *top, *right, *bottom], close=True)
    side = path([edge[-1], *bottom[::-1], right[-1], (right[-1][0], right[-1][1] + 46), *[(x, y + 46) for x, y in bottom], (edge[-1][0], edge[-1][1] + 46)], close=True)
    bubbles, placed = "", [(*p, size(x)) for x, p in zip(lessons, at)]
    for _ in range(900):
        bx, by, br = rng.uniform(55, W - 55), rng.uniform(52, H - 100), rng.uniform(3, 11)
        if all(math.dist((bx, by), (qx, qy)) > br + qr + 7 for qx, qy, qr in placed):
            placed.append((bx, by, br))
            bubbles += f'<circle cx="{bx:.0f}" cy="{by:.0f}" r="{br:.1f}"/>'
        if len(placed) > 175:
            break
    cuts = "".join(f'<ellipse cx="{x}" cy="{H - 50 + rng.uniform(-6, 10):.0f}" rx="{rng.uniform(8, 24):.0f}" ry="{rng.uniform(6, 13):.0f}"/>' for x in range(90, W - 60, 74) if rng.random() > .3)
    holes = "".join(f'<g class="peak stop" data-url="{x.url}" style="--c:{COLOURS[x.part["id"]]}">{hole(*p, size(x))}</g>' for x, p in zip(lessons, at))
    flags = ""
    for part in site.parts:
        if part.get("planned"):
            continue
        px, py = at[lessons.index(part["lessons"][0])]
        text = part["short"]
        w = 30 + (11.6 if text > 'z' else 9.6) * len(text)
        left = -1 if px > W - 260 else 1
        flags += (f'<g class="pick" style="--c:{COLOURS[part["id"]]}" transform="translate({px:.0f} {py - size(part["lessons"][0]) + 2:.0f})"><path class="stick" d="M0 0V-58"/>'
                  f'<path class="cloth" d="M0-60h{left * w:.0f}l{-left * 9} 13 {left * 9} 13H0z"/><text x="{left * w / 2 - left * 3:.0f}" y="-41">{text}</text></g>')
    svg = (f'<svg class="art" viewBox="0 -30 {W} {H + 30}" aria-hidden="true"><path class="side" d="{side}"/><g class="cuts">{cuts}</g><path class="slab" d="{slab}"/><g class="bubbles">{bubbles}</g>'
           f'<path class="crumbs" d="{path(at)}"/>{holes}{flags}<g class="you"><g class="mouse">{MOUSE}</g></g></svg>')

    def draw(x, i, n, current):
        step = 1150 / n
        r = min(size(x), step / 2 - 2)
        cx, cy = 25 + step * (i + .5), 50 + 9 * math.sin(i * 1.4)
        return f'<g class="stop" data-url="{x.url}">{hole(cx, cy, r)}</g>' + (f'<g transform="translate({cx:.0f} {cy - 5:.0f}) scale(1.150)" class="mouse">{MOUSE}</g>' if current else "")

    strips = {u: s.replace('class="mouse">', 'class="mouse" pointer-events="none">') for u, s in links(site, draw, 1200, 100, lambda x: '<rect class="slice" x="4" y="6" width="1192" height="88" rx="16"/>').items()}
    return {"art": svg, "stops": [stop(x, *p, size(x)) for x, p in zip(lessons, at)], "strips": strips, "colours": COLOURS, "words": {
        "title": "Պանիր", "head": "Պանիրն ուտում են կտոր առ կտոր", "unit": "անցք",
        "note": "Ամեն անցքը մեկ դաս է, և որքան երկար են տեսադասերը, այնքան մեծ է անցքը։ Մուկը նստած է այնտեղ, որտեղ դուք եք, իսկ ավարտած դասերն արդեն կերված են։"}}
