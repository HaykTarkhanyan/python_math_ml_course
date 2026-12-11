# Review of VISION_DOCS_PLAN.md (video 13), 2026-12-11

A Claude Fable 5.2 subagent reviewed the first draft of `VISION_DOCS_PLAN.md` at the instructor's request ("ask fable
to review/criticize/improve the plan"). It got the plan, the context files and the instructor's requirements, not
Claude's own opinions. Its report is kept verbatim below.

**Checked by Claude before applying (2026-12-11):**
- arXiv 2608.05911, Table 4 (unaltered pages): Tesseract default 22.1, Tesseract (Calfa) 20.5, CRAFT + Tesseract (Calfa)
  5.0, Calfa OCR 4.0, Gemini 3 Flash 6.3, Qwen2.5-VL 72B 37.3, Qwen3-VL 32B 33.0% CER; "No hallucination was observed
  on the test set" (Gemini). arXiv 2611.30603 only cites these numbers (footnote 7, its reference [33]).
- armstat 2012 Science section (`99471453.pdf`): 0 Armenian letters in the text layer; Armenian extracts as "Ð³Û³ëï³ÝÇ"
  (font TimesArmenianPSMT). 2025 section `99563658.pdf`: 5,211 Armenian, 4,784 Cyrillic, 4,579 Latin letters
  (`pdftotext -enc UTF-8`; Fable's PyMuPDF count was 5,191 Armenian).
- The spreadsheet archive `https://armstat.am/file/doc/99569953.7z` answers 200 OK, 963,000 bytes.
- OpenRouter's OCR post: 16 of 45 transcripts corrected a deliberate misspelling; median page 1,070 prompt tokens
  (DeepSeek) against 3,314 (Grok); $0.04 to $16.42 per 1,000 pages; its code raises on `finish_reason != "stop"`.
- Calfa's Hugging Face model is tagged `license:cc-by-nc-4.0`.
- The line references into L33 (576 tokens), deck 08 ("Cut where the author already cut") and the tools deck ("The
  loop reads text it did not write", line 500) are right.
- Not checked: Azure, Textract and Google Vision language lists; Docling's OCR language lists (taken from the review,
  to recheck at build time).

How each point was applied: `VISION_DOCS_PLAN.md`, section "What the Fable review changed".

---

## The report

I checked sources by reading them and read five armstat PDFs in RAM with PyMuPDF (no files written). Not checked: the
contents of armstat's Excel archive, live OpenRouter prices, Jina's hosted multi-vector parameter. Scope comments are
about build dependencies and repetition, not length (SLIDE_STYLE line 70).

### 1. Problems

**P1 - high - Notebook B: the "answer key for free" does not measure OCR quality.**
- The pypdf/PyMuPDF text layer of a table page comes out one cell per line with hyphenated breaks ("կազմակերպութ-\nյուններ"), so page-level CER mostly scores reading order and Markdown pipes.
- The yearbook is trilingual: in three 2025 sections letters are about 36% Armenian, 33% Cyrillic, 31% Latin (e.g. 5,191 / 4,784 / 4,579 in `99563658.pdf`). The "Armenian bake-off" is two-thirds not Armenian.
- CER counts a wrong digit as one character. OpenRouter's own OCR post found invented values that error rates did not reveal.
- Fix:
  - CER only on cropped prose blocks, key de-hyphenated and whitespace-normalised, model output stripped of Markdown.
  - Report CER per script (Armenian, Cyrillic, Latin, digits).
  - Headline metric on table pages: "numbers exactly right, k of N".

**P2 - high - Sources: one misattributed, and the failure claim is one-sided.**
- The 6.3% vs 33-37% CER numbers are Table 4 of arXiv 2608.05911 (Western Armenian newspaper ads), not 2611.30603, whose abstract has no such numbers.
- Same table: Calfa OCR 4.0% and CRAFT + Tesseract (Calfa) 5.0% beat Gemini 3 Flash; Calfa-trained Tesseract alone 20.5% vs default 22.1%.
- The paper reports "No hallucination was observed" for Gemini; the drift is Qwen only, "a property of the model, not of VLMs in general".
- Fix for section 2: "How each one fails: measured on our pages. One paper on 20th-century Western Armenian ads (2608.05911) found two open Qwen models drifting into fluent wrong Armenian while Gemini 3 Flash did not; older print, not our documents." Drop "OCR produces visible garbage; a vision model produces fluent wrong text" as a rule.

**P3 - high - Section 4 / Q75: a hosted embedding API is not "ColPali and its successors".**
- OpenRouter does serve image embedders (`voyageai/voyage-multimodal-3.5`, `google/gemini-embedding-2`, a free Nemotron, Titan), so no new key is needed. As far as I know all are one vector per page; I did not confirm this on their pages.
- Deck 11's own table (`llms/04_rag/11_rag_advanced.tex:1017-1021`) has one vector per page at 58.8, below text at 67.0; ColPali's 81.3 comes from many vectors. ViDoRe V3 also credits late interaction.
- Recall@k on about 30 near-identical table pages is noise.
- Trilingual pages confound "works for Armenian": an image embedder can match the English column.
- Fix (Q73 stays):
  - Answer Q75 with one OpenRouter model and label the arm "one vector per page image"; keep ColPali as cited.
  - Corpus: the whole 2025 yearbook (24 PDFs, about 620 pages).
  - At least 40 questions per group, each asked in Armenian and English, reported as counts.
  - Cost guess: 620 pages at 150 dpi is about 1.35 billion pixels, about $0.8 at the $0.60 per billion pixels in the listing (not checked live). Above the ask line.

**P4 - high - Tools: three contestants are not what the plan assumes.**
- Docling: its docs list no Armenian for EasyOCR or RapidOCR. On scans it is "Docling layout + Tesseract hye"; on born-digital pages it reads the text layer. Judge it on tables and reading order only.
- Calfa's model: the Hugging Face tag is CC BY-NC 4.0, it is trained on 20th-century and damaged print, and it is Armenian only.
- Trilingual pages need `hye+rus+eng`.
- Nothing is installed: no `tesseract` on PATH, no docling or pytesseract in `ma`.
- Fix: rename the rows "Tesseract hye+rus+eng", "Tesseract Calfa+rus+eng (non-commercial licence)", "Docling layout + Tesseract".

**P5 - medium - The Armenian trap is real, and it beats blurred renders as the hard case.**
- 2012 yearbook, Science (`https://armstat.am/file/doc/99471453.pdf`): 0 Armenian Unicode letters of 12,130. Armenian extracts as "Ð³Û³ëï³ÝÇ íÇ×³Ï³·ñ³Ï³Ý" (old 8-bit TimesArmenian font); Russian and English are fine.
- 2025 (3 of 24 sections): clean Unicode from Word 2019.
- Fix:
  - Replace "(to verify at build time)" with this result.
  - Teach the practitioner fix: detect by the share of U+0531-058F letters, convert with an ArmSCII-8 character map (free, exact) before reaching for OCR. The mapped text is also a free key for real 2012 pages.
  - Call the degraded renders "simulated scans" (Q69 says real only) and make the phone photos required.

**P6 - medium - Section 3 / Notebook C: the key and the sum check.**
- The 2025 yearbook page has "Download Excel file" (`https://armstat.am/file/doc/99569953.7z`). Use it as the cell key instead of hand-checking 20-30 tables.
- Add one slide line: "look for a structured source before OCR" (deck 10 already says tables are a database question, `10_rag_generation_eval.tex:1761`).
- "Parts add up to the total" will false-alarm on "of which" rows and rounding. Score the check as a detector against the key (errors caught, missed, false alarms) and report the share of cells any check covers.

**P7 - medium - "B0b's method" is not a callback.**
- B0b was never taught. Students saw one flat strict schema (`04_llm_api.ipynb`, 5g).
- Table schemas are the hard part: strict mode needs fixed keys, so a wide table must be long format (row label, column label, year, value, unit).
- Fix: add that frame and cell, or teach B0b first.

**P8 - medium - The L33 borrow: 3 of 5 frames do not fit.**
- `ml/ch12_vlm/L33_vlm_seeing.tex`: "An image is expensive" uses LLaVA-1.5's 576 tokens (2023), which no API in the notebook bills.
- "What the resize destroys" is a market photo, not a page.
- The hallucination frame (lines 747-769) is an unmeasured kitchen example.
- Fix: keep patchify and the arithmetic, reworded without "ch9". Regenerate the resize figure on an armstat table page. Replace the hallucination frame with the measured error gallery.

**P9 - medium - Section 1 measurement.**
- Billed tokens are not comparable across providers (OpenRouter's post: median 1,070 to 3,314 prompt tokens for the same pages), and providers downscale internally.
- Fix: report dollars per page and the resolution each model received, plus digit accuracy on a full page vs the cropped table.

**P10 - medium - Order.** Section 1 (patches) comes before the free option. Move it after layout parsers, where a vision model first becomes necessary.

**P11 - medium - Practitioner gaps.**
- Cloud document services: Azure Document Intelligence lists Armenian for detection only, Textract lists six languages, Google Vision lists `hy`. One cited row, pointing to video 15.
- Reasoning tokens eat `max_tokens`; OpenRouter's post saw truncation returned as 200 OK. Turn reasoning off and log `finish_reason`.
- A routing frame: text layer valid, then use it; otherwise OCR or a vision model; then validate.

**P12 - low - Repetition.** One line each, not a frame:
- Structure chunking: deck 08, lines 298-316.
- ColPali numbers: deck 11, lines 1002-1030.
- Indirect injection: `05_tool_calls.tex`, lines 500-517.

**P13 - low - Dependency.** Part D needs video 12, which is unbuilt with Q23 and Q25 open. Build A-C first.

**P14 - low - Data source.** `www.armstat.am` refuses connections and `armstat.am` refused 1 of my 7 requests. Download once with retries and keep copies.

**P15 - low - Cold open.** Pick the page after measuring and show "k of N pages".

### 2. Improvements, by value

1. Make "numbers exactly right" the headline metric everywhere (P1, P6): digits are what a statistics user needs.
2. Add the 2012 file as a four-way demo (raw text layer, character map, OCR, vision model): a real failure with a free fix.
3. Measure the injection demo: white text is in the text layer but invisible to the image pipeline, small print the reverse. One document, two pipelines.
4. Cite OpenRouter's post for "silent corrections" (16 of 45 transcripts fixed a deliberate misspelling) and plant one misspelling in a test page.
5. Teach the edit-distance table once here. No delivered deck has it, and video 14's word error rate can reuse it.
6. Cite ViDoRe V3 for "search text, answer from the page image" instead of "used in industry".
7. Name the parser benchmark on the slide (OmniDocBench, from memory, not checked this session).
8. Cut the personal-data frame to a pointer: the corpus has no personal data to show.

### 3. Claims checked

- **Confirmed, with a rename:** OpenRouter engines are `cloudflare-ai` (free), `mistral-ocr` ($2 per 1,000 pages; $2.2 for US-region requests), `native`. `pdf-text` is deprecated and redirects. https://openrouter.ai/docs/guides/overview/multimodal/pdfs
- **Confirmed:** ViDoRe V3 has about 26,000 pages, 3,099 queries, 6 languages; visual retrievers beat textual ones; late interaction and reranking help. https://arxiv.org/abs/2601.08620
- **Contradicted (source and framing):** the Gemini 6.3% vs Qwen 33-37% numbers. https://arxiv.org/abs/2608.05911 (not https://arxiv.org/abs/2611.30603)
- **Confirmed, with a gap:** Calfa CER 11.75-48.93 falls to 3.99-13.47, on four line types. The licence is CC BY-NC 4.0; the blog says only "open source". https://calfa.fr/blog/57, https://huggingface.co/calfa-ai/hye-tesseract
- **Partly confirmed:** 2607.00596 says Tesseract and EasyOCR "perform poorly on historical fonts", with no numbers. https://arxiv.org/abs/2607.00596
- **Contradicted for Armenian:** Docling's EasyOCR and RapidOCR lists have no Armenian. https://docling-project.github.io/docling/concepts/OCR_native/
- **Confirmed:** armstat spreadsheet versions exist. https://armstat.am/en/?nid=586&year=2025
- **Measured:** the 2025 text layer is Unicode; the 2012 one is not (P5).
- **Confirmed:** OpenRouter serves image embedding models. https://openrouter.ai/voyageai/voyage-multimodal-3.5, https://openrouter.ai/docs/features/embeddings
- **New:** Azure has no Armenian extraction; Textract has six languages. https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/language-support/ocr, https://docs.aws.amazon.com/textract/latest/dg/supported-languages.html
- **Supports the cost guess:** $0.04 to $16.42 per 1,000 pages in OpenRouter's test. https://openrouter.ai/blog/insights/best-ocr-model/
