# Video 13 - Vision and documents: outline (deck `13_vision_docs` and notebook `13_vision_docs_solution`)

**Status:** approved 2026-12-11 (Q82-Q85, end of file), built 2026-12-22. What the build changed: "Changes while building"
at the end. Plan and decisions: `llms/VISION_DOCS_PLAN.md` (Q68-Q79),
DECISIONS #133.

Evidence labels used below: **measured** (by the notebook or a probe, number saved to `results/`), **cited**
(source named on the slide), **illustration** (labelled as such on the slide).

## Checked before writing this outline (2026-12-11)

- **The spreadsheets are a usable answer key.** Armstat's 2025 archive (`99569953.7z`, 19 `.xlsx` files, one per
  section, one sheet per table, e.g. `Tab.2.5.`) against the section PDFs' text layers, 4 sections (Population,
  Labour market, Agriculture, Prices and tariffs; 149 pages): every spreadsheet number with 4 or more digits appears
  in its PDF, 3,534 of 3,534 (3 differ only in display: the sheet formats 1174.40, the PDF prints `1 174.4`). Control:
  the Population sheet against two other sections' PDFs finds 0.9% and 4.2%, so the matches are not chance. Each
  sheet carries the table title and row labels in Armenian, English and Russian.
- **The 2012 fix works.** The 2012 Science section (`99471453.pdf`, 10 pages): 0 Armenian letters in the text layer.
  Decoding its Latin-1 characters with the ArmSCII-8 map gives 4,817 Armenian letters and no undecoded old-font
  characters: «Ð³Û³ëï³ÝÇ íÇ×³Ï³·ñ³Ï³Ý ï³ñ»·Çñù» becomes «Հայաստանի վիճակագրական տարեգիրք». One glyph needs one
  more entry (բ arrives as a Greek μ: «ուսուցմամμ»), and letter-spaced headings come out one letter per word.
- `openpyxl==3.1.5` added to `ma` (reads the key); PyMuPDF was already there.

## Deck, frame by frame

Skeleton per `ml/SLIDE_STYLE.md`: cold open, Outline, a `[plain]` transition before each section (and at the turns
inside long sections), rules between table rows, Recap with a "Next:" box. Figures from `py_src/v13_figs.py`, which
reads the notebook's `results/*.json`.

### 0. Cold open (2 frames)

1. **"The 2012 yearbook, copied out"** - left: the page as printed (crop of page 1); right: what its text layer gives,
   «Ð³Û³ëï³ÝÇ íÇ×³Ï³·ñ³Ï³Ý ï³ñ»·Çñù»; the Russian and English columns on the same page come out fine. Measured: 0
   Armenian letters of N in the section. Figure `v13_01_coldopen`.
2. **"Four ways to get the Armenian back"** - predict first ("which would you try first, and what does each cost?"),
   then the table: raw text layer / character map / Tesseract / a vision model; errors, seconds and dollars per page.
   Measured. Takeaway: check the text layer before paying for OCR.

Outline frame.

### 1. Four routes to text, cheapest first (transition: "A PDF is not text. It is instructions for drawing a page.")

3. **"What a PDF stores"** - glyph codes, positions, fonts; the font maps a code to a shape. Old Armenian fonts put
   Armenian shapes on Latin code points, so the shape is right and the code is wrong. One glyph's journey: code 0xD0,
   old font, shape Հ; in Unicode the same letter is U+0540. Illustration (small figure).
4. **"Is this text layer any good? One number per page"** - the share of letters in the Armenian block
   (U+0531-U+058F), 2012 pages against 2025 pages. Measured (histogram, `v13_02_layer_check`). Trilingual pages sit
   near a third, not near 100%.
5. **"The character map, by hand"** - ArmSCII-8: from 0xB2, capital and small letters alternate; decode
   Ð³Û³ëï³ÝÇ letter by letter into Հայաստանի. By-hand frame. Note the one glyph the map misses (μ for բ).
6. **"A good text layer is still not a table"** - a 2025 table page and its text layer: one cell per line, words
   hyphenated across lines, three languages interleaved. Measured (crop plus extracted text, `v13_03_table_text`).
7. *Transition:* "When there is no text layer, or it lies."
8. **"Route 2: classic OCR"** - Tesseract: find the lines, read each with an LSTM (the RNN chapter's sequence model,
   reading a line left to right); language packs `hye+rus+eng` because the pages are trilingual; Calfa's Armenian
   model (trained on 20th-century print; CC BY-NC 4.0). Cited.
9. **"Route 3: layout parsers"** - Docling detects regions (title, text, table, figure: the CNN chapter's object
   detection, on a page), rebuilds tables and reading order. Its own OCR engines list no Armenian, so on scans it runs
   with Tesseract. Measured: Docling's regions drawn on an armstat page (`v13_04_docling_regions`).
10. **"Route 4: a vision model reads the page"** - send the image, get text back; strong on layout, and it can write
    what is not there (section 3). Pointer frame.
11. **"Cloud document services"** - Azure Document Intelligence, AWS Textract, Google Cloud Vision: what each lists
    for Armenian and the price per 1,000 pages, from their pages (checked at build time). Points to video 14. Cited.
12. **"Choose the route before you pay"** - flowchart: a structured source exists? use it (here the spreadsheets: all
    3,534 checked numbers are in them); text layer passes the check? use it; otherwise OCR or a vision model; validate
    either way. Figure `v13_05_routing`. Takeaway box.

### 2. When a vision model is needed (transition: "A model that reads text has to turn a picture into tokens first.")

13. **"Patches become tokens"** - borrowed from L33, without its "ch9" references.
14. **"The arithmetic"** - borrowed from L33: (H/p) x (W/p) tokens; large pages are cut into tiles. Illustration.
15. **"Predict: what happens to small print when the page is shrunk?"** - the same armstat table page at three
    resolutions; numbers read right by one vision model at each. Measured (`v13_06_resize`).
16. **"What a page costs"** - dollars per page and the resolution each model received, for the 3-4 vision models and
    `mistral-ocr`. Billed tokens are not comparable: OpenRouter's test counted a median page as 1,070 prompt tokens
    for DeepSeek and 3,314 for Grok (cited). Measured (`v13_07_cost`).
17. **"Sending a page"** - the one code frame: an image as a data URL; a PDF with the file-parser engine; reasoning
    off; `finish_reason` checked. Watch-out box: a transcript cut short still arrives as a normal response.

### 3. Scoring OCR, and how each route fails (transition: "Every route makes mistakes. Which ones matters.")

18. **"Edit distance, by hand"** - one short Armenian line against an OCR output; the table of edits; character and
    word error rate. By-hand frame. Video 12 (voice) used the same count on words.
19. **"What exactly to score"** - error rate only on cropped prose blocks (key de-hyphenated, spaces normalised,
    Markdown stripped), per script (Armenian, Cyrillic, Latin, digits); on table pages "numbers exactly right, k of
    N". Measured example: a transcript with every number right but the cells in another order scores a high error
    rate on the whole page.
20. **"Predict: on a real scan, which route makes fewer errors?"**
21. **"Simulated scans"** - error rate per script against degradation level, one line per route; labelled
    "simulated". Measured (`v13_08_degradation`).
22. **"Real scans and the 2012 pages"** - 3-5 proofread Armenian Wikisource pages (books, said on the slide) and the 2012 pages; table: error rate per script and numbers exactly right, per route.
    Measured.
23. *Transition:* "Same score, different mistakes."
24. **"How each one fails"** - error gallery from our pages: OCR swaps look-alike letters; a vision model skips a
    line, "corrects" the planted misspelling, or invents a digit. Measured (`v13_09_gallery`).
25. **"What others found"** - arXiv 2608.05911, 20th-century Western Armenian ads, unaltered pages: Calfa OCR 4.0%,
    CRAFT + Calfa-trained Tesseract 5.0%, Gemini 3 Flash 6.3%, Qwen3-VL 32B 33.0%, Qwen2.5-VL 72B 37.3%, default
    Tesseract 22.1% CER; the Qwen models drifted into fluent wrong Armenian, Gemini showed no hallucination. OpenRouter's
    test: 16 of 45 transcripts corrected a deliberate misspelling. Cited. Takeaway box.

### 4. From a table to checked JSON (transition: "The goal is not text. It is the numbers, in their rows and columns.")

26. **"Wide table, long records"** - strict structured output needs fixed keys; a table with years as columns becomes
    one record per cell: row label, column label, year, value, unit. By hand on one row of `Tab.2.5`
    (population by age group): one row, five records.
27. **"The schema"** - the JSON schema, short.
28. **"Cells exactly right"** - three routes against the spreadsheet key: text layer to an LLM, page image to a vision
    model, Docling's table. Measured (`v13_10_table_scores`).
29. **"Sum checks as a detector"** - the parts add up to the printed total: errors caught, errors missed, false alarms
    ("of which" rows and rounding), and the share of cells any check covers. Measured.
30. **"The review queue"** - rows that fail a check go to a person; cost per table. Takeaway box.

### 5. Documents into RAG (transition: "Now the pages go back into video 11's pipeline.")

31. **"Chunking a statistics yearbook"** - deck 08's "cut where the author already cut", in one line; tables kept
    whole, as Markdown; which language columns to keep.
32. **"Three ways to find the page"** - text retrieval on the parsed chunks; search the text, answer from the page
    image; page-image retrieval with Gemini Embedding 2, labelled "one vector per page image" (the ColPali paper's table, in `xx_rag_advanced`: that kind
    scored 58.8 in 2024, ColPali's many vectors 81.3). Illustration figure.
33. **"Predict: which route wins on table questions, and on prose?"**
34. **"Results"** - about 20 questions per group (answer in a table, in prose), each asked in Armenian and in English,
    149 pages; counts per route, with a line that numbers this small are noisy. Measured (`v13_11_rag`).
35. **"What ViDoRe V3 found"** - visual retrievers ahead of text-only ones; late interaction and reranking help. Cited.

### 6. What goes wrong in production (transition: "The document can talk back.")

36. **"One document, two pipelines"** - an instruction in white text is in the text layer and invisible in the image;
    the same instruction in tiny print is the reverse. Measured: which pipeline follows which. One line back to the
    tools deck ("the loop reads text it did not write").
37. **"Where the pages go"** - personal data in real documents (this corpus has none): redaction, the data region,
    video 14. Visual hallucination: see the gallery (frame 24).

### Recap and Next (1 frame)

38. **Recap** - six lines, one per section; **Next:** cloud AI platforms (video 14): where a request is
    processed, and who may keep it.

About 44 pages with the Outline and transitions.

## Notebook `13_vision_docs_solution.ipynb` (the instructor's demo)

Built and executed by `py_src/build_vision_docs_nb.py` (CONVENTIONS "Notebooks": helpers live in the notebook, steps
numbered, the first call of each kind prints everything, later ones one line; the saved run is quoted with its date).

| Part | What happens | Saves | Needs |
|---|---|---|---|
| A. Data | download (with retries) or load the cached copies: 2012 Science, 4 sections of 2025, the spreadsheets; the layer check on every page | `results/v13_layers.json` | - |
| B. The 2012 fix | character map; Tesseract and one vision model on the same pages; key = the mapped text | `results/v13_2012.json` | Tesseract output from the instructor's run |
| C. A page into a vision model | data URL and PDF engines; resolution received, dollars per page; reasoning off, `finish_reason` | `results/v13_cost.json` | API |
| D. The bake-off | simulated scans at 3 levels of about 8 pages; 3-5 proofread Wikisource scans; all routes; scores per script; numbers right; planted misspelling | `results/v13_bakeoff.json` | API; Tesseract and Docling outputs |
| E. Tables to JSON | about 25 tables; long format; key from the spreadsheets; sum-check detector | `results/v13_tables.json` | API |
| F. Into RAG | 149 pages; three routes; about 80 questions (2 groups x 20 x 2 languages) | `results/v13_rag.json` | API; video 11's pipeline |
| G. Hidden instructions | one document, two pipelines | `results/v13_injection.json` | API |
| Homework | the bake-off on another 2012 section, or tables to JSON on a fifth 2025 section | - | - |

Local runs outside the notebook (instructor's machine only, Q71): `py_src/v13_local_ocr.py` runs Tesseract (`hye+rus+eng`,
Calfa + `rus+eng`) and Docling over the same pages and saves their outputs to `results/`, which the notebook reads.
Paid calls log to `results/v13_calls.jsonl` (cost ledger).

Build order: A to E and G first; F after video 11 exists (since 2026-12-24 it does: ATE-2 and Weaviate, DECISIONS #142).

Cost, a guess: about 40 pages through 4 models for the bake-off, 25 tables through 2-3 routes, 149 page embeddings and
about 240 answers for RAG: roughly $2-5 in all, most of it the frontier model. Priced live before each batch; anything at
$0.25 or more per command is asked first.

## Files

- `13_vision_docs.tex` / `.pdf` (+ `_notes.pdf` copy until taught), `13_vision_docs_OUTLINE.md` (this file)
- `13_vision_docs_solution.ipynb` + `.html`
- `py_src/`: `build_vision_docs_nb.py`, `v13_local_ocr.py`, `v13_figs.py`
- `data/armstat/`: the PDFs and spreadsheets (Q82), `data/wikisource/` (the scans and their transcriptions)
- `results/`, `fig/`

## Decided on this outline (instructor, 2026-12-11)

- **Q82** The armstat files are committed in `data/armstat/` (5 PDFs and the spreadsheet archive, about 5.7 MB; URLs
  and hashes in `data/armstat/SOURCES.md`). The notebook uses these copies.
- **Q83** The corpus is the 4 checked sections: Population, Labour market, Agriculture, Prices and tariffs (149 pages),
  plus the 2012 Science section for the cold open.
- **Q84** No phone photos ("i wont do work, get from web if needed"). The real-scan rows use 3-5 pages from Armenian
  Wikisource instead: scanned books with a page-by-page transcription (the `Էջ:` namespace), so the key is
  human-checked. These are books, not statistics reports; the slide says so. Frames 20-22 change accordingly
  ("on a real scan" instead of "on a phone photo").
- **Q85** Outline approved without a page review; build started the same day.

## Changes while building (2026-12-22)

- **Part F and frame 34 (RAG measured on these pages) are out** until the RAG practical exists (DECISIONS #135). Frames
  31-33 and 35 stay, as text.
- **New frames:** Docling's broken-layer check misses the old font; the real-scans table; "A high error rate, and nothing
  misread" (Gemini's 32% and 52% are reading order, all numbers right); "When the sums agree and the table is wrong"; "Count
  the rows, then check the sums".
- **Frame 36 turned around:** hidden orders were ignored (0 of 6), hidden false facts were believed (5 of 6);
  `py_src/v13_injection.py`, 12 calls.
- **Frame 15 (three resolutions) is folded** into the tokens table and the degradation figure.
- **Tables:** 10, not 25. Docling is scored from its saved raw cells (`results/v13_docling_raw.json`).
- **Docling's rotation step** is measured on and off at two image scales (`py_src/v13_rotation.py`).
