"""Yerevan on its hills, built of tuff. Every lesson is a house, taller when its videos are longer; finishing a lesson lights its windows."""
from craft import dice, links, stop

W, H = 1400, 690
TUFF = {"python": ("#d98f7c", "#c97a68", "#e3a390"), "libraries": ("#e2a56f", "#cf8f5b", "#ecb988"), "math": ("#b58a96", "#a27785", "#c69ea8"), "ml": ("#bf6a50", "#a9563f", "#cf8067"), "llms": ("#e6c07c", "#d3a95f", "#f0d095")}
COLOURS = {"python": "#a84f3a", "libraries": "#9a5a1f", "math": "#7c4a5b", "ml": "#93351d", "llms": "#80600f", "future": "#6d6f7a", "misc": "#6d6f7a"}
TERRACES = [(("ml", "llms"), 330, .26, 130, 1290), (("math",), 505, .30, 40, 1362), (("python", "libraries"), 668, .31, 20, 1382)]


def house(x, left, base, width, height, tone, kind):
    dark, light = TUFF[x.part["id"]][1], TUFF[x.part["id"]][2]
    top, mid = base - height, left + width / 2
    out = f'<rect fill="{tone}" x="{left:.1f}" y="{top:.1f}" width="{width:.1f}" height="{height:.1f}"/><rect fill="{light}" x="{left - 1.5:.1f}" y="{top - 4:.1f}" width="{width + 3:.1f}" height="4.500"/>'
    if kind == 0:
        out += f'<path fill="{dark}" d="M{left + 3:.1f} {top - 4:.1f}L{mid:.1f} {top - 15:.1f}L{left + width - 3:.1f} {top - 4:.1f}z"/>'
    elif kind == 1:
        out += f'<path fill="{dark}" d="M{left + width * .2:.1f} {top - 4:.1f}v-11h5v11zM{left + width * .2 + 8:.1f} {top - 4:.1f}v-7h4v7z"/>'
    elif kind == 2:
        out += f'<rect fill="{dark}" x="{left + width * .18:.1f}" y="{top - 14:.1f}" width="{width * .34:.1f}" height="10"/>'
    # The arch of the ground floor, then rows of windows.
    door = min(width * .36, 13)
    out += f'<path class="arch" d="M{mid - door / 2:.1f} {base:.1f}v-9a{door / 2:.1f} {door / 2:.1f} 0 0 1 {door:.1f} 0v9z"/>'
    columns = max(2, int(width // 10.5))
    step, panes = width / columns, ""
    y = top + 8
    while y < base - 25:
        for c in range(columns):
            px = left + step * (c + .5)
            panes += f"M{px - 2.2:.1f} {y + 7:.1f}v-5a2.200 2.200 0 0 1 4.400 0v5z"
        y += 13.5
    return out + f'<path class="panes" d="{panes}"/>'


def data(site):
    rng, parts = dice(), {p["id"]: p for p in site.parts}
    art, stops, looks = "", [], {}
    trees = lambda y, a, b, n: "".join(f'<circle cx="{rng.uniform(a, b):.0f}" cy="{y + rng.uniform(-5, 3):.0f}" r="{rng.uniform(5, 11):.0f}"/>' for _ in range(n))  # noqa: E731
    for ids, base, scale, start, end in TERRACES:
        lessons = [x for i in ids for x in parts[i]["lessons"]]
        weights = [rng.uniform(.82, 1.2) + min(x.seconds / 60, 400) / 900 for x in lessons]
        unit = (end - start - 5 * (len(lessons) - 1)) / sum(weights)
        hill = f"M0 {base - 6}Q350 {base - 24} 700 {base - 8}T1400 {base - 12}V{H}H0z"
        art += f'<path class="hill" d="{hill}"/>'
        left = start
        for i, (x, weight) in enumerate(zip(lessons, weights)):
            width, height = weight * unit, 46 + scale * x.seconds / 60
            tone, kind = TUFF[x.part["id"]][0 if i % 2 else 2] if i % 3 else TUFF[x.part["id"]][0], rng.randrange(5)
            art += f'<g class="peak stop" data-url="{x.url}">{house(x, left, base, width, height, tone, kind)}</g>'
            looks[x.url] = (width, height, tone, kind)
            stops.append(stop(x, left + width / 2, base - height / 2, min(width, height) / 2))
            stops[-1]["r"] = round(width / 2 - 8, 1)
            left += width + 5
        art += f'<g class="trees">{trees(base + 3, 0, W, 60)}</g>'
    order = {x.url: i for i, x in enumerate(site.lessons)}
    stops.sort(key=lambda s: order[s["u"]])
    names = "".join(f'<text x="{x}" y="{y}">{parts[i]["name"]}</text>' for i, x, y in (("python", 340, 686), ("libraries", 1040, 686), ("math", 700, 523), ("ml", 560, 348), ("llms", 1130, 348)))
    ararat = ('<path class="far" d="M150 330C240 270 290 235 345 222L372 214 398 226C450 246 480 262 520 268 600 236 660 168 718 118L748 98 782 92 812 104 850 138C920 196 1010 262 1130 300L1290 330z"/>'
              '<path class="cap" d="M664 166L718 118 748 98 782 92 812 104 850 138 892 172 866 164 846 178 820 156 796 176 768 154 742 176 716 160 694 176z"/><path class="cap" d="M330 226L345 222 372 214 398 226 412 232 396 236 380 228 362 236 346 230z"/>')
    tower = '<path class="tower" d="M1330 300V150M1330 150V70M1318 300l12-150 12 150M1322 200h16M1320 240h20M1326 130h8v14h-8z"/>'
    svg = f'<svg class="art" viewBox="0 40 {W} {H - 40}" aria-hidden="true">{ararat}{tower}{art}<g class="places">{names}</g><g class="you"><path d="M0-14l-9-15a10.500 10.500 0 1 1 18 0z"/><circle cy="-34" r="4"/></g></svg>'
    for s in stops:
        s["top"] = 1

    def draw(x, i, n, current):
        step = 1190 / n
        width, height, tone, kind = looks.get(x.url, (34, 60, "#a7a9b3", 4))
        width, height = min(width, step - 4), min(26 + height * .42, 104)
        if x.part["id"] not in TUFF:
            return f'<rect fill="#a7a9b3" x="{5 + step * i:.0f}" y="50" width="{min(40, step - 4):.0f}" height="60"/>'
        left = 5 + step * i + (step - width) / 2
        return f'<g class="stop{" now" if current else ""}" data-url="{x.url}">{house(x, left, 128, width, height, tone, kind)}</g>' + (f'<path class="pin" transform="translate({left + width / 2:.0f} {118 - height:.0f}) scale(.800)" d="M0-6l-9-15a10.500 10.500 0 1 1 18 0z"/>' if current else "")

    return {"art": svg, "stops": stops, "strips": links(site, draw, 1200, 130), "colours": COLOURS, "words": {
        "title": "Քաղաք", "head": "Վարդագույն քաղաք", "unit": "շենք",
        "note": "Ամեն շենքը մեկ դաս է, իսկ բարձրությունը՝ դրա տեսադասերի տևողությունը։ Երբ ավարտում եք դասը, լույսերը վառվում են։"}}
