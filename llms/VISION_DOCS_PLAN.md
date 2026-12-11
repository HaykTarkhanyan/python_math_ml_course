# Plan: video 13, Vision and documents

**Status:** plan agreed in the interview of 2026-12-11 (Q68-Q79, end of the file), reviewed the same day by a Claude
Fable 5.2 subagent and revised (what changed: second-to-last section). Nothing built yet. Next: the frame-by-frame
outline for approval, then the build. Plan page: `llms/TWO_STREAMS_PROPOSAL.html`, node B8. DECISIONS #133.

## Why this session

Real corpora are PDFs and scans, not clean text. After video 12 students can search and answer over clean text. This
session covers the step before that (a document becomes text, a table or JSON), measures how often it goes wrong,
and puts the result back into the RAG pipeline.

Job snapshot of 2026-10-28 (`_knowledge/ml_job_market/`): "Multimodal / VLM" is named in 8 of 78 global LLM
postings and 2 of 74 Armenian ones; RAG in 54 of 78, LLM provider APIs in 40 of 78. My reading, not a measurement:
document work mostly hides inside "RAG" and "LLM APIs" in postings.

## What students already have, so it is not repeated

| Where | What it gave them | Use here |
|---|---|---|
| CNN chapter (delivered) | detection, segmentation, YOLO, open-vocabulary detection, one ViT hand-off slide | a layout parser's region detector is object detection on a page: one callback |
| RNN chapter, 54 road to attention (delivered) | attention as an idea | enough for "patches become tokens", not for ViT internals |
| B0 notebook (video 04) | OpenRouter with the `openai` SDK, tokens and cost, one flat strict JSON schema (part 5g) | same calls with an image or a PDF attached; the table schema needs one new frame (section 4) |
| Deck 08 | "Cut where the author already cut" (structure chunking, around line 300); "scans need OCR" in one bullet | one line, not a frame |
| Deck 10 | tables are a database question (line 1761) | the "structured source first" line |
| Deck 11 | ColPali frame (lines 1002-1030): one vector per page image 58.8, parsing 67.0, ColPali 81.3 nDCG@5 | one line; section 5 measures the one-vector kind |
| Tools deck 05 | "The loop reads text it did not write" (line 500): indirect injection | one line; section 6 measures the document version |
| Video 12 (to build) | chunk, embed, BM25 by hand, recall@k | notebook part D runs on it |

B0b (`llms/02_decoding/xx_job_extraction_*`) was shelved and never taught, so it is not a callback. L33 ("How a
model sees", `ml/ch12_vlm/`, never taught) assumes transformer theory, which comes in video 18. Only two of its frames
are borrowed (patchify, the token arithmetic), reworded without its "ch9" references. Its other candidates do not
fit: "an image is expensive" is built on LLaVA-1.5's 576 tokens (2023), which no API here bills; "what the resize
destroys" uses a market photo; the hallucination frame is an unmeasured example. Section 2 regenerates the resize
figure on a statistics page, and the measured error gallery replaces the hallucination frame.

## Shape (Q68, Q70)

One session: a deck of about 35-40 frames for the ideas and the measured results, and a notebook that produces those
results. The notebook is the instructor's worked demo (like B0b was meant to be): students watch and get the executed
notebook and its HTML export. Local installs (Tesseract, Docling) and API spend stay on the instructor's machine;
their outputs are saved, so the notebook reads without them. Every number on a slide comes from the notebook's saved
results JSON.

## Data (Q69, Q74, Q77, Q79)

All real Armenian statistics reports from armstat.am.

- **2025 yearbook:** 24 section PDFs, made in Word 2019, real Unicode text layer. Trilingual: one section
  (`99563658.pdf`) has 5,211 Armenian, 4,784 Cyrillic and 4,579 Latin letters (measured 2026-12-11). Armstat also
  publishes the tables as spreadsheets (`https://armstat.am/file/doc/99569953.7z`, 963 KB): the answer key for table
  cells, so nothing is hand-checked.
- **2012 yearbook:** set in an old 8-bit font (TimesArmenian). In the Science section (`99471453.pdf`) the text layer
  has 0 Armenian letters; Armenian comes out as "Ð³Û³ëï³ÝÇ", while the Russian and English text extracts fine
  (measured). A character map from the old encoding to Unicode fixes it exactly; the mapped text is then a free key for
  real 2012 pages.
- **Scans (Q77):** simulated scans of 2025 pages at a few degradation levels, labelled "simulated" on every slide, for
  an error-against-quality curve (the method of arXiv 2608.05911); plus 3-5 phone photos of printed pages that the
  instructor takes (required), keyed from the same text layer.
- **RAG corpus (Q79):** 4-6 sections, about 150 pages; about 20 questions per group (answer in a table, answer in
  prose), each asked in Armenian and in English. Reported as counts ("14 of 20"), with a line that numbers this small
  are noisy.
- **Download once, keep copies:** `www.armstat.am` refuses connections, and `armstat.am` refused 1 of 7 requests in
  the review's check. Download with retries and keep the files locally.

## Deck, section by section (draft; frame list comes with the outline)

0. **Cold open (Q78).** The 2012 PDF and what its text layer gives: "Ð³Û³ëï³ÝÇ". Four fixes side by side, measured:
   the raw text layer, a character map, OCR, a vision model; accuracy and cost per page. The free fix wins.
1. **Four routes to text, cheapest first.**
   - The text layer: free and instant. Check it before trusting it: the share of Armenian letters (U+0531-U+058F)
     tells a broken layer from a good one. Even a good layer breaks reading order and hyphenates words, and a table
     comes out one cell per line.
   - A routing frame: valid text layer, use it; otherwise OCR or a vision model; validate either way. Before any of
     it, look for a structured source (here, armstat's spreadsheets).
   - Classic OCR: Tesseract with Armenian, Russian and English (`hye+rus+eng`), and with Calfa's Armenian model
     (trained on 20th-century print; CC BY-NC 4.0).
   - Layout parsers: Docling finds the regions (the CNN chapter's object detection on a page), rebuilds tables and
     reading order. Its built-in OCR engines (EasyOCR, RapidOCR) list no Armenian, so on scans it runs as "Docling
     layout + Tesseract"; on born-digital pages it reads the text layer. Judged on tables and reading order.
   - Cloud document services, one cited row: Azure Document Intelligence, AWS Textract, Google Cloud Vision, and what
     each lists for Armenian (to check on their pages at build time). Points to video 15.
2. **When a vision model is needed: how a page gets in.**
   - Patches become tokens (the two L33 frames).
   - Shrinking a page: the resize figure regenerated on an armstat table page.
   - Cost: dollars per page and the resolution each model actually received, not billed tokens, which providers
     count differently (OpenRouter's test: a median page was 1,070 prompt tokens for DeepSeek and 3,314 for Grok).
     Digit accuracy on the full page against the cropped table.
   - Through OpenRouter: an image as a data URL; a PDF with the file-parser engines `cloudflare-ai` (free),
     `mistral-ocr` ($2 per 1,000 pages; $2.2 for US-region requests) or `native` (input tokens). Turn reasoning off and
     check `finish_reason`: a transcript cut short still arrives as a normal response.
3. **Scoring OCR, and how each route fails.**
   - Edit distance worked by hand on one line: character and word error rate. Video 14 reuses it for speech.
   - What is scored: error rate only on cropped prose blocks (key de-hyphenated and whitespace-normalised, Markdown
     stripped from the model output), reported per script (Armenian, Cyrillic, Latin, digits). On table pages the
     headline is "numbers exactly right, k of N": one wrong digit counts as one character in an error rate, and it is
     the error a statistics user cares about.
   - The bake-off: the simulated-scan curve and the phone photos.
   - How each one fails, measured on our pages, as an error gallery (predict first). One test page carries a planted
     misspelling: in OpenRouter's test, 16 of 45 transcripts "corrected" a deliberate misspelling, and models invented
     digits on a faded receipt. Literature for comparison: on 20th-century Western Armenian newspaper ads (arXiv
     2608.05911, Table 4, unaltered pages) Calfa OCR scored 4.0% CER, CRAFT + Calfa-trained Tesseract 5.0%, Gemini 3
     Flash 6.3%, Qwen3-VL 32B 33.0%, Qwen2.5-VL 72B 37.3%, default Tesseract 22.1%. The two open Qwen models drifted
     into fluent wrong Armenian; for Gemini "no hallucination was observed". Older print, not our documents.
4. **From a table to checked JSON.**
   - The schema: strict structured output needs fixed keys, so a wide table goes in long format, one record per cell:
     row label, column label, year, value, unit. (New: students saw only one flat schema.)
   - Scored against armstat's spreadsheets: cells exactly right.
   - Sum checks (the parts add up to the printed total) as a detector, scored against the key: errors caught, errors
     missed, false alarms ("of which" rows and rounding trip it), and the share of cells any check covers. Failed
     rows go to a review queue. Cost per page.
5. **Documents into RAG** (notebook part D, built after video 12).
   - Structure chunking from deck 08 in one line; tables kept whole, as Markdown.
   - Three routes on the same questions: text retrieval; search the text and answer from the page image (ViDoRe V3,
     2026, cited for it); page-image retrieval with Gemini Embedding 2 through OpenRouter (Q73, Q75), labelled "one
     vector per page image", the kind deck 11's table scored 58.8 in 2024. ColPali's many vectors stay cited, not run.
   - Armenian and English versions of each question reported separately: on a trilingual page an image embedder can
     match the English column.
6. **What goes wrong in production.**
   - Hidden instructions, measured: one document, two pipelines. White text is in the text layer but invisible to the
     image pipeline; tiny print is the reverse. One line back to the tools deck.
   - Personal data: one pointer line (this corpus has none), and where the pages go: the data region, video 15.
   - Visual hallucination: the error gallery of section 3, not a new example.
7. **Recap**, then "Next: voice" (video 14).

## Notebook, part by part (draft)

- **A. An image and a PDF through OpenRouter:** dollars per page, the resolution each model received,
  `finish_reason` checked.
- **B. The bake-off:** the 2012 four-way comparison (text layer, character map, OCR, vision model); 2025 simulated
  scans at a few levels plus the phone photos. Contestants: Tesseract `hye+rus+eng`, Tesseract with Calfa's model
  plus `rus+eng`, Docling layout + Tesseract, 3-4 vision models through OpenRouter, the `mistral-ocr` engine. Metrics
  as in section 3; the planted misspelling.
- **C. Tables to JSON:** long format, the spreadsheet key, sum checks scored as a detector.
- **D. Into RAG:** about 150 pages, the three routes, Armenian and English questions; the hidden-instruction demo.

Build order: A to C first (no dependency); D after video 12 exists (its Q23 embedding model and Q25 corpus are still
open). Installs for the instructor's run: the Tesseract binary with `hye`, `rus`, `eng` and Calfa's model; Docling
added to `ma` with `uv add --project ma --bounds exact docling`.

Cost: a guess until priced live before each batch (spend rule: ask at $0.25 or more per command). OpenRouter's own
test ran from $0.04 to $16.42 per 1,000 pages, so a few hundred pages through 4-5 models is cents to a few dollars,
depending on whether a frontier model is in the set.

## Tool choices (decided)

- Vision models through OpenRouter (#110): a cheap Gemini Flash-class model, a GPT mini-class model, an open
  Qwen-VL-class model, one frontier model for the ceiling. Model IDs checked against the live list at build time.
- Page-image embeddings: Gemini Embedding 2 through OpenRouter (Q75); no new key. On 2026-12-11, 11 of OpenRouter's
  42 embedding models took images.
- Local: Tesseract and Docling in the instructor's run only (Q71).

## Where it lives (Q76)

`llms/05_vision_docs/`, after one rename for the whole industry block: 05 vision, 06 voice, 07 cloud, 08 shipping
(05-08 reserved; each folder is created when its session is built), theory folders 05-16 become 09-20.

## Left out

Image generation (L34), video understanding, screenshot and computer-use agents, training an OCR model, CLIP and
connector internals (L33 stays in "Maybe in future"), handwriting, ColPali itself (cited only).

## Decisions (instructor, 2026-12-11)

- **Q68** A short deck and a notebook.
- **Q69** Real Armenian documents only (not the recommended "both").
- **Q70** The notebook is the instructor's worked demo.
- **Q71** Tesseract and Docling run in the instructor's run only.
- **Q72** All sections stay: image tokens and OCR, page to JSON, documents into RAG, production risks.
- **Q73** Page-image retrieval through a hosted multimodal embedding API (not the recommended "deck frames only").
- **Q74** Documents: statistics reports.
- **Q75** One model, Gemini Embedding 2, through OpenRouter (not the recommended "compare 3").
- **Q76** One folder rename now for the four industry sessions.
- **Q77** Simulated scans labelled as such, plus required phone photos.
- **Q78** Cold open: the 2012 text layer and its four fixes.
- **Q79** RAG corpus: a few sections, about 150 pages (not the recommended whole yearbook).
- **Q82-Q85** (on the outline, `05_vision_docs/13_vision_docs_OUTLINE.md`): the armstat files are committed; the 4
  checked sections (Population, Labour market, Agriculture, Prices and tariffs; 149 pages); no phone photos, so the
  real-scan rows use proofread pages from Armenian Wikisource (scanned books with a human-checked transcription;
  this replaces Q77's photos); the outline approved, build started.

## What the Fable review changed (2026-12-11)

Its 15 points were checked before applying; all the checked facts held.

- Metrics: page-level error rate on table pages mostly scores reading order, so error rate is computed on prose
  blocks per script, and "numbers exactly right" is the headline on tables (P1).
- Sources: the Gemini 6.3% against Qwen 33-37% numbers come from arXiv 2608.05911 (Table 4), not 2611.30603, which
  only cites them; the same table has Calfa OCR and CRAFT + Tesseract ahead of Gemini, and Gemini without
  hallucinations, so "vision models write fluent wrong text" is no longer stated as a rule (P2).
- Page-image retrieval is labelled "one vector per page image", not "ColPali" (P3).
- Contestants renamed to what they are: Tesseract needs `rus+eng` for trilingual pages; Docling has no Armenian OCR of
  its own; Calfa's model is CC BY-NC 4.0 and trained on older print (P4).
- The Armenian trap was measured (2012: 0 Armenian letters) and became the cold open (P5, Q78).
- The spreadsheet archive is the table key; sum checks are scored as a detector (P6).
- New frame for the long-format table schema, since B0b was never taught (P7).
- Only two L33 frames borrowed (P8). Cost in dollars per page, not billed tokens (P9). Section order cheapest
  route first (P10). Added: cloud document services row, `finish_reason` check, routing frame (P11). Earlier material
  as one-line callbacks (P12). Part D after video 12 (P13). Download once with retries (P14). Cold open measured (P15).
- Improvements taken: the hidden-instruction demo measured on two pipelines, the planted misspelling, the edit
  distance frame reused by video 14, personal data cut to a pointer.

## Sources (checked 2026-12-11)

- OpenRouter PDF inputs and engine prices: https://openrouter.ai/docs/guides/overview/multimodal/pdfs
- OpenRouter's OCR test (15 vision models, Mistral OCR, Tesseract; 16 of 45 corrected a misspelling; median 1,070 vs
  3,314 prompt tokens per page; $0.04 to $16.42 per 1,000 pages): https://openrouter.ai/blog/insights/best-ocr-model/
- OpenRouter embeddings with image input: https://openrouter.ai/docs/api_reference/embeddings
- Armenian diaspora press ads, the OCR comparison (Table 4) and the hallucination check: https://arxiv.org/abs/2608.05911
- Armenian epigraphy (cites the comparison above): https://arxiv.org/abs/2611.30603
- Calfa's Armenian Tesseract model (vendor CER on 4 line types: 11.75-48.93% default, 3.99-13.47% theirs):
  https://calfa.fr/blog/57, https://huggingface.co/calfa-ai/hye-tesseract
- Historical Armenian newspapers (stock Tesseract and EasyOCR weak on historical fonts): https://arxiv.org/abs/2607.00596
- ViDoRe V3 (26,000 pages, 3,099 queries, 6 languages; visual retrievers ahead of text-only; late interaction and
  reranking help): https://arxiv.org/abs/2601.08620
- Docling's OCR engines: https://docling-project.github.io/docling/concepts/OCR_native/
- Armstat 2025 yearbook and its spreadsheet archive: https://armstat.am/en/?nid=586&year=2025
- Cloud OCR languages (to recheck at build time): https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/language-support/ocr,
  https://docs.aws.amazon.com/textract/latest/dg/supported-languages.html
- Parser comparisons (vendor-run, disagree): https://www.marktechpost.com/2026/07/24/datalab-marker-v2-vs-mineru-docling-and-liteparse-benchmark-breakdown/
