"""What the maps share: the marks of the lessons, the rectangle of every part, the piece of map above a lesson."""
import html

from craft import path


def main_parts(site):
    return [p for p in site.parts if not p.get("planned")]


def rectangles(parts, place, pad=(62, 44)):
    """{part: [x, y, width, height]} around the stops of every part, and "*" around all of them."""
    def around(points, px, py):
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        return [round(v) for v in (min(xs) - px, min(ys) - py, max(xs) - min(xs) + 2 * px, max(ys) - min(ys) + 2 * py)]
    return {p["id"]: around([place[x.url] for x in p["lessons"]], *pad) for p in parts} | {"*": around(list(place.values()), 70, 60)}


def dots(lessons, at):
    return "".join(f'<circle class="peak stop" data-url="{x.url}" cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="5"/>' for x, p in zip(lessons, at))


def lands(parts, place, colours):
    """A broad band along the stops of every part: it lights up when one points at the part."""
    return "".join(f'<path class="land" data-part="{p["id"]}" style="--c:{colours[p["id"]]}" d="{path([place[x.url] for x in p["lessons"]])}"/>' for p in parts)


def names(parts, spots):
    return "".join(f'<text data-part="{p["id"]}" x="{spots[p["id"]][0]}" y="{spots[p["id"]][1]}">{p["short"]}</text>' for p in parts)


YOU = '<g class="you"><circle r="14"/><circle r="7"/></g>'


def strips(site, lessons, at, picture, line=""):
    """The map around each lesson; picture(prefix) gives the <image> elements."""
    place, out = {x.url: p for x, p in zip(lessons, at)}, {}
    for x in site.lessons:
        px, py = place.get(x.url, at[-1])
        near = "".join(f'<a href="{x.up()}{y.url}" tabindex="-1"><title>{html.escape(y.title)}</title><circle class="{"now" if y is x else "peak way-point"}" data-url="{y.url}" cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{9 if y is x else 5}"/></a>'
                       for y, q in zip(lessons, at) if abs(q[0] - px) < 460 and abs(q[1] - py) < 75)
        out[x.url] = f'<svg viewBox="{px - 450:.0f} {py - 56:.0f} 900 125" preserveAspectRatio="xMidYMid slice" aria-hidden="true">{picture(x.up() + "_ui/design/")}{line}{near}</svg>'
    return out
