"""Helpers of the picture designs."""
import html
import math
import random

SEED = 509


def main_lessons(site):
    return [x for x in site.lessons if not x.part.get("planned")]


def spline(points, per=24):
    """A smooth curve through the points (Catmull-Rom), as a list of points at equal distances."""
    p = [points[0], *points, points[-1]]
    curve = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        for k in range(per):
            t = k / per
            curve.append(tuple(.5 * (2 * b[i] + (c[i] - a[i]) * t + (2 * a[i] - 5 * b[i] + 4 * c[i] - d[i]) * t * t + (3 * b[i] - a[i] - 3 * c[i] + d[i]) * t ** 3) for i in (0, 1)))
    return [*curve, points[-1]]


def spread(curve, n):
    """n points at equal distances along a curve."""
    walked = [0]
    for a, b in zip(curve, curve[1:]):
        walked.append(walked[-1] + math.dist(a, b))
    out, k = [], 0
    for i in range(n):
        want = walked[-1] * i / (n - 1)
        while k < len(curve) - 2 and walked[k + 1] < want:
            k += 1
        t = (want - walked[k]) / (walked[k + 1] - walked[k])
        out.append((curve[k][0] + (curve[k + 1][0] - curve[k][0]) * t, curve[k][1] + (curve[k + 1][1] - curve[k][1]) * t))
    return out


def path(points, close=False):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + ("Z" if close else "")


def stop(x, px, py, r):
    return {"u": x.url, "p": x.part["id"], "t": f"{x.number} {x.name}", "d": ", ".join(filter(None, (x.part["name"], x.length, f"{len(x.problems)} խնդիր" if x.problems else ""))),
            "x": round(px, 1), "y": round(py, 1), "r": round(r, 1)}


def links(site, draw, width, height, extra=lambda x: ""):
    """The strip above every lesson: all lessons of its part, each a link. draw(lesson, place, count, current) gives its mark."""
    strips = {}
    for x in site.lessons:
        row = x.part["lessons"]
        marks = "".join(f'<a href="{x.up()}{y.url}" tabindex="-1"><title>{html.escape(y.title)}</title>{draw(y, i, len(row), y is x)}</a>' for i, y in enumerate(row))
        marks = marks.replace('class="stop', 'class="peak stop')             # site.js marks the finished ones by this class
        strips[x.url] = f'<svg viewBox="0 0 {width} {height}" aria-hidden="true">{extra(x)}{marks}</svg>'
    return strips


def dice():
    return random.Random(SEED)
