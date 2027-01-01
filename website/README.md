# The course website

Our own site generator. It reads the same lessons as Quarto did (`.qmd` and `.ipynb`, listed in `_quarto.yml`) and
writes plain HTML with our own design. Why and what else was considered: DECISIONS #150.

```bash
./ma/.venv/Scripts/python.exe website/build.py            # into website/_site, ~7 s when few lessons changed
./ma/.venv/Scripts/python.exe website/build.py --serve    # the same, then http://127.0.0.1:8791
```

The first build, and every build after a change in `content.py`, converts all 98 lessons: 1 to 2 minutes. Needs `git`,
`pandoc` 3.9 and `node` on PATH, and the packages of `website/requirements.txt`, which the course environment already has. Without
it, on any system: `uv run --no-project --python 3.11 --with-requirements website/requirements.txt website/build.py`.

## Everyday work

| You want to | Do |
|---|---|
| Edit a lesson | Edit its `.qmd` or `.ipynb`, as before. Nothing in it is specific to this site |
| Add a lesson | Add it to `_quarto.yml`. The mountain, the lists and the search follow by themselves |
| Get the length of a new video | `./ma/.venv/Scripts/python.exe website/tools/update_videos.py` (~15 s). Without it the video shows no length and its mountain stays low |
| Change the schedule, links or "where we are now" | `index.qmd`, the welcome box. The home page shows its 📅 🔗 ❓ sections and the state of each part from 📚. If one of them is gone, the build stops and says which |
| Change a colour, a name of a part, the first sentence | `site.toml` |

## What a lesson's Markdown turns into

| In the lesson | On the page |
|---|---|
| Photo from `background_photos/` above the first heading, with its credit line | Cover, shrunk to a few hundred KB, also the preview picture in Telegram |
| A list item that is only a YouTube link | Player with a picture and the length, plays in place |
| A list item with only emoji links (`🎞️ ... · 📝 ...`) | Buttons |
| `### Title {data-difficulty="2"}`, `{.bonus-problem}` | Problem with 🧀, a tick for "solved", filters above the first one |
| `::: {.callout-tip collapse="true" title="Solution"}` | "Solution" button |
| A section with only `TBD` | One quiet line |
| Plotly output of a notebook | Working chart, loaded when one scrolls to it |

## Files

| File | What |
|---|---|
| `build.py` | Reads the list, runs the conversion, pictures, mountains, search index, writes `_site/` |
| `content.py` | One lesson to HTML (pandoc, then our changes) |
| `site.toml`, `data/videos.json` | Texts and settings; video lengths |
| `templates/`, `static/` | Pages; `site.css`, `site.js`, fonts, KaTeX's style |
| `designs/` | Proposals for the look, to choose from (30 December 2026): `preview.py --serve`, then http://127.0.0.1:8792/designs.html (`chooser.py` builds that page) |
| `tools/check_site.py` | Every internal link, picture and `#anchor` of the built site, ~20 s. Run it before pushing |
| `tools/seo.py` | Last step over the finished pages, of Quarto or of `build.py`: descriptions, share pictures, `sitemap.xml` (DECISIONS #152). Runs in `publish.yml`; when this site goes live, its step stays |
| `tools/compare_with_live.py` | Every page against the live one: words, links, problems, formulas |
| `tools/katex.min.js` | KaTeX 0.19.4, used only while building |
| `_site/`, `.cache/` | Output and kept work, both ignored by git. Deleting them is safe |

Finished lessons and solved problems are kept in the visitor's own browser (`localStorage`, keys `metric.*`). There are no
accounts, so another phone or browser starts empty. From other servers a page loads the stills and players of YouTube, the
visitor counter in the footer (the one every lesson has had) and, on pages with charts, plotly.

Fonts: Montserrat Armenian (headings) and Mardoto (text), both found on fonter.am; JetBrains Mono for code.
