"""One standalone page that shows all designs side by side, from the screenshots in .playwright-mcp/d_<name>_<view>.jpeg.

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
    ("A", "table", "Periodic table", "Every lesson is an element, and the whole course is on one screen.",
     "Your course fills an 18-column table exactly: Python 18, Libraries 18, Math 18 + 13, ML 13 + LLM 5. Np, Pd, Gd, Fe, Ag and Ra are real elements too. "
     "Finished lessons fill with colour. A lesson page has its row of elements on top, so one click goes anywhere in the part.",
     "Finding any lesson at once, seeing progress at a glance.", "One has to learn the symbols; names in the cells are small. A new lesson in a full row starts another row."),
    ("B", "metro", "Metro map", "Parts are lines, lessons are stations, and lines meet where you need both.",
     "The map shows what the course is built on: Libraries and Math meet where ML starts. Every lesson page has the strip from above the metro doors, "
     "with the previous and the next station. A train rides through the course when the page opens.",
     "Showing the order of things, and always knowing where you are.", "The map takes most of the first screen, and on a phone one swipes along it."),
    ("C", "kino", "Kino", "275 hours of video, so it works like a cinema.",
     "The newest lesson is on the big screen, every part is a shelf that opens at your first unfinished lesson. A lesson starts with the player and the list of its "
     "recordings; the text below it is on a light page. The photos and video stills do all the decorating.",
     "Watching. Your photos look best here.", "Homework and slides come second. The home page is dark by design, and a shelf hides what is further right."),
    ("D", "notebook", "Squared notebook", "The school notebook, with a red margin and the teacher's red pen.",
     "Students sign the cover with their own name (it stays in their browser). Lessons are a table of contents, and finishing one draws a red tick in the margin. "
     "Photos are taped onto the page.",
     "Warmth and your informal tone; the calmest list of lessons.", "The handwriting is harder to read in long titles, and some will find it childish next to LLMs."),
    ("E", "desk", "Desk", "No theme at all: what is next, when is class, what is unsolved.",
     "Built from Codex's strongest idea. The parts are tabs, so the plan fits on one screen. A lesson opens with a compact title and the recording right under it, "
     "and one button copies the link to the exact place for a question in Telegram.",
     "Speed and convenience. The best lesson page of the six.", "It is the least memorable one."),
    ("F", "mountains", "Mountains", "The first design, without terrain on the photos.",
     "Your photos are left alone in a plain frame, and the small mountains in the lists are video stills now. The range on the home page is still there.",
     "A strong first impression.", "You said you do not like the terrain, and the home page is still built on it."),
]


def picture(name, view, width):
    image = Image.open(SHOTS / f"d_{name}_{view}.jpeg").convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def section(letter, name, title, idea, text, good, risk):
    link = f"http://127.0.0.1:8792/{name}/index.html"
    return f"""
<details open id="{name}"><summary><h2>{letter}. {title}</h2></summary>
<p class="idea">{idea}</p>
<p><a class="open" href="{link}" target="_blank">Open {title} and click around</a></p>
<img src="{picture(name, 'home', 1120)}" alt="{title}: home page">
<div class="pair"><img src="{picture(name, 'lesson', 900)}" alt="{title}: a lesson"><img src="{picture(name, 'phone', 300)}" alt="{title}: home page on a phone"></div>
<p>{html.escape(text)}</p>
<ul><li><b>Best at:</b> {html.escape(good)}</li><li><b>Risk:</b> {html.escape(risk)}</li></ul>
</details>"""


def main():
    rows = "".join(f'<tr><td>{d[0]}</td><td><a href="#{d[1]}">{d[2]}</a></td><td>{html.escape(d[3])}</td><td>{html.escape(d[5])}</td></tr>' for d in DESIGNS)
    toc = "".join(f'<a href="#{d[1]}">{d[0]}. {d[2]}</a>' for d in DESIGNS)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Six designs for the course website</title>
<style>
body {{ margin: 0; font: 17px/1.6 system-ui, sans-serif; color: #1b2430; background: #fff; }}
nav {{ position: fixed; top: 0; left: 0; bottom: 0; width: 13.5rem; padding: 1.6rem 1.2rem; box-sizing: border-box; background: #f2f4f6; overflow-y: auto; }}
nav a {{ display: block; padding: .35rem .6rem; color: #41505f; text-decoration: none; border-left: 3px solid transparent; }} nav a.on {{ color: #1b2430; font-weight: 600; border-color: #d90012; }}
main {{ max-width: 71rem; margin-left: 13.5rem; padding: 1.6rem 2.4rem 5rem; }}
h1 {{ font-size: 2rem; margin: 0 0 .4rem; }} h2 {{ display: inline; font-size: 1.55rem; }} summary {{ cursor: pointer; padding: 1rem 0 .3rem; }} details {{ border-top: 1px solid #dbe0e6; margin-top: 1.6rem; scroll-margin-top: .5rem; }}
.idea {{ font-size: 1.15rem; margin: .3rem 0 .8rem; }} img {{ display: block; max-width: 100%; height: auto; border: 1px solid #cfd6de; }} .pair {{ display: grid; grid-template-columns: 900fr 270fr; gap: 1rem; align-items: start; margin-top: 1rem; }}
.open {{ display: inline-block; padding: .5rem 1rem; background: #1b2430; color: #fff; border-radius: 5px; text-decoration: none; }}
table {{ border-collapse: collapse; width: 100%; table-layout: fixed; }} td, th {{ padding: .5rem .7rem .5rem 0; border-bottom: 1px solid #dbe0e6; text-align: left; vertical-align: top; }} col.a {{ width: 2rem; }} col.b {{ width: 10rem; }}
@media (max-width: 60rem) {{ nav {{ position: static; width: auto; }} main {{ margin: 0; padding: 1rem; }} .pair {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<nav><a href="#top">All six</a>{toc}</nav>
<main id="top"><h1>Six designs for the course website</h1>
<p>All six hold the same 98 lessons and have search, dark theme, progress, problems and videos that play in the page. Only the look and the way around differ. You can mix them, for example "A's home page with E's lesson page".</p>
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
