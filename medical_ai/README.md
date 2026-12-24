# medical_ai/ - a self-study path into medical AI research

For someone who knows machine learning and wants to do research in medical AI. Built around the work of Daniel Rückert's AI in Medicine lab at TUM. Not part of the course website: open `index.html` in a browser.

| Folder | What is in it |
|:--|:--|
| `index.html` | Overview: two routes (about 10 h and about 30 h), all pages with tick boxes |
| `fast_track/` | A map of the lab with a searchable list of its 2025-2026 papers; preparation for talking about research; all terms in one list with a card trainer |
| `lessons/` | 12 lessons with interactive figures, worked examples, questions and open research questions |
| `papers/` | Explainers of 8 papers. `papers/pdf/` holds the stamped PDFs locally (57 MB, not in git; the links are on each page) |
| `src/` | The sources: Markdown, demo scripts (`.js`), references (`.bib`), pictures, `page.css`, `page.js`, `WRITING_GUIDE.md` |
| `tools/` | Builder and checks, see below |

Every page is one standalone HTML file without outside loads.

## Change something

Edit the source in `src/`, never the built HTML. From the repository root:

```bash
./ma/.venv/Scripts/python.exe medical_ai/tools/build_pages.py 04     # one page (~2 s); without a number: all pages (~15 s)
python -I medical_ai/tools/check_refs.py                             # every reference against the DOI registry (cached)
python medical_ai/tools/check_pages.py                               # all pages in a headless browser (~2 s a page)
python -I medical_ai/tools/collect_terms.py                          # after changing a cheat sheet or glossary, then rebuild 03_words
python -I medical_ai/tools/fetch_lab_works.py                        # refresh the lab's paper list from OpenAlex (~10 s), then rebuild 01_lab
```

`check_pages.py` needs the system Python (Playwright, psutil); the builder needs the `ma` environment and pandoc. How to write a page: `src/WRITING_GUIDE.md`.

The demos use made-up numbers and say so. Written with an AI assistant in December 2026; law, approvals and the state of the art change, so look at the year next to such statements.
