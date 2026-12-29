"""One standalone page that shows all designs side by side, from the screenshots in .playwright-mcp/ (e_<view>_<name>.jpeg, for the long branch l6_*.jpeg).

    ./ma/.venv/Scripts/python.exe website/designs/chooser.py        # writes website/_designs/designs.html, ~5 s
"""
import base64
import html
import io
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SHOTS = ROOT / ".playwright-mcp"
OUT = ROOT / "website/_designs/designs.html"

DESIGNS = [
    ("A1", "atlas_contour", "Atlas, second edition", "The atlas you picked, with the lessons inside it.",
     "Click a part, on the map or in the legend: the map flies there, and the legend turns into the list of its lessons, with ticks and lengths. Point at a lesson and its stop lights up, and the other way round. "
     "All 31 names of Mathematics now fit on the map, and there is no second list under it any more.",
     "The clearest map: names, heights and trail are easy to read.", "The calmest of the three looks, close to what you have already seen."),
    ("A2", "atlas_relief", "Relief atlas", "The same atlas on a landscape with light and shadow.",
     "Everything works as in A1, but the country is modelled in 3D, by day in the light theme and by moonlight in the dark one.",
     "The strongest first impression among the maps, above all in the dark.", "Names are a little harder to read on the rocks, and the picture adds about 0.75 MB."),
    ("A3", "atlas_islands", "Islands", "Every part is an island of its own.",
     "Ferries connect the islands in the order of the course. The twelve topics that may come later are small islands with a question mark that nobody has charted yet, and next to them the map says 'Այստեղ վիշապներ կան' (here be dragons). "
     "Landlocked Armenia finally gets a sea.",
     "One sees at once where a part begins and ends. The most playful one.", "The way from Python to the LLMs is less of a single road."),
    ("B1", "branch_open", "Branch that opens", "The branch you picked, and a click brings a fruit close.",
     "The home page looks as before. Click a fruit: it fills the screen, the lesson numbers appear in its seeds, and its lessons stand beside it. Tick one, and a seed flies into the fruit and ripens.",
     "Simple and clean, with the most room for the headline.", "On a phone the whole branch is small, until one opens a fruit."),
    ("B2", "branch_long", "Long branch", "The branch grows down the page, each fruit beside its own lessons.",
     "Nothing has to be opened: you scroll, and the fruit stays beside its list until the last lesson of the part. Then the branch carries you to the next one.",
     "All lessons are visible without a click, on a phone as well.", "The home page is long, about 6,000 pixels."),
    ("B3", "branch_tree", "Tree", "The whole pomegranate tree.",
     "Python and Mathematics hang low and heavy, the LLMs are at the top, and above them the tree still blossoms with what may come later. Fruits open as in B1. In the dark theme it is night in the garden.",
     "The whole course in one picture that also fits a phone screen. My favourite.", "The order of the parts is not drawn, only the list shows it."),
    ("A0", "trail_atlas", "Atlas, as you picked it", "For comparison.", "", "", ""),
    ("B0", "nur_branch", "Branch, as you picked it", "For comparison.", "", "", ""),
]
FIRST = ("trail_atlas", "nur_branch")
LONG = {"far": "l6_top", "near": "l6_lib", "dark": "k6_math", "lesson": "e_lesson_branch_open", "phone": "l6_phone2"}


def picture(name, view, width):
    file = f"d_{name}_list" if name in FIRST else LONG[view] if name == "branch_long" else f"e_{view}_{name}"
    image = Image.open(SHOTS / f"{file}.jpeg").convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def section(letter, name, title, idea, text, good, risk):
    link = f"http://127.0.0.1:8792/{name}/index.html"
    show = lambda view, width, what: f'<img src="{picture(name, view, width)}" alt="{title}: {what}">'  # noqa: E731
    more = "" if name in FIRST else f"""<p>{html.escape(text)}</p>
<ul><li><b>Best at:</b> {html.escape(good)}</li><li><b>Risk:</b> {html.escape(risk)}</li></ul>"""
    phones = show("phone", 300, "on a phone") + ("" if name == "branch_long" else show("phone2", 300, "a part opened on a phone"))
    rest = "" if name in FIRST else f"""<p class="cap">{"Further down:" if name == "branch_long" else "After a click on Mathematics:"}</p>{show("near", 1120, "a part")}
<p class="cap">In the dark:</p>{show("dark", 1120, "dark theme")}<p class="cap">On a phone, and the top of a lesson:</p><div class="pair"><div class="phones">{phones}</div>{show("lesson", 900, "a lesson")}</div>"""
    return f"""
<details open id="{name}"><summary><h2>{letter}. {title}</h2></summary>
<p class="idea">{idea}</p>{more}
<p><a class="open" href="{link}" target="_blank">Open {title} and click around</a></p>
<p class="cap">After 24 finished lessons:</p>{show("far", 1120, "home page")}{rest}
</details>"""


def main():
    rows = "".join(f'<tr><td>{d[0]}</td><td><a href="#{d[1]}">{d[2]}</a></td><td>{html.escape(d[3])}</td><td>{html.escape(d[5])}</td></tr>' for d in DESIGNS if d[1] not in FIRST)
    toc = "".join(f'<a href="#{d[1]}">{d[0]}. {d[2]}</a>' for d in DESIGNS)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Fourth round: three atlases, three branches</title>
<style>
body {{ margin: 0; font: 17px/1.6 system-ui, sans-serif; color: #1b2430; background: #fff; }}
nav {{ position: fixed; top: 0; left: 0; bottom: 0; width: 13.5rem; padding: 1.6rem 1.2rem; box-sizing: border-box; background: #f2f4f6; overflow-y: auto; }}
nav a {{ display: block; padding: .35rem .6rem; color: #41505f; text-decoration: none; border-left: 3px solid transparent; }} nav a.on {{ color: #1b2430; font-weight: 600; border-color: #d90012; }}
main {{ max-width: 71rem; margin-left: 13.5rem; padding: 1.6rem 2.4rem 5rem; }}
h1 {{ font-size: 2rem; margin: 0 0 .4rem; }} h2 {{ display: inline; font-size: 1.55rem; }} summary {{ cursor: pointer; padding: 1rem 0 .3rem; }} details {{ border-top: 1px solid #dbe0e6; margin-top: 1.6rem; scroll-margin-top: .5rem; }}
.idea {{ font-size: 1.15rem; margin: .3rem 0 .8rem; }} img {{ display: block; max-width: 100%; height: auto; border: 1px solid #cfd6de; }} .cap {{ margin: 1rem 0 .3rem; color: #56626f; }} .phones {{ display: flex; gap: .6rem; }} .phones img {{ width: 0; flex: 1; max-width: 260px; }} .pair {{ display: grid; grid-template-columns: 520fr 600fr; gap: 1rem; align-items: start; margin-top: 1rem; }}
.open {{ display: inline-block; padding: .5rem 1rem; background: #1b2430; color: #fff; border-radius: 5px; text-decoration: none; }}
table {{ border-collapse: collapse; width: 100%; table-layout: fixed; }} td, th {{ padding: .5rem .7rem .5rem 0; border-bottom: 1px solid #dbe0e6; text-align: left; vertical-align: top; }} col.a {{ width: 2rem; }} col.b {{ width: 10rem; }}
@media (max-width: 60rem) {{ nav {{ position: static; width: auto; }} main {{ margin: 0; padding: 1rem; }} .pair {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<nav><a href="#top">All of them</a>{toc}</nav>
<main id="top"><h1>Fourth round: three atlases, three branches</h1>
<p>Built on your two picks, Atlas and Branch. New in all of them: click a part and it comes close, its lessons stand beside it with ticks, and on a phone the picture stays on top while the list runs under it (B2 shows everything without a click). Each one is a working site with all 98 lessons.</p>
<table><colgroup><col class="a"><col class="b"><col><col></colgroup><tr><th></th><th>Design</th><th>Idea</th><th>Best at</th></tr>{rows}</table>
{"".join(section(*d) for d in DESIGNS)}
</main>
<script>
const links = [...document.querySelectorAll("nav a")], places = links.map((a) => document.querySelector(a.hash));
const mark = () => {{ let k = 0; places.forEach((p, i) => {{ if (p.getBoundingClientRect().top < 140) k = i; }}); links.forEach((a, i) => a.classList.toggle("on", i === k)); }};
addEventListener("scroll", mark, {{ passive: true }}); mark();
</script></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
