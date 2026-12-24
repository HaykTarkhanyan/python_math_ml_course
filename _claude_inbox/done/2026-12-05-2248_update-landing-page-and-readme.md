# Update the landing page and the README: they still describe the course as it was in February

From: a CV session on 5 Dec 2026 (MCML application). While checking the course for the CV, Hayk said the landing page is outdated and asked for a note here to update it.

## What is outdated (checked 5 Dec 2026, against `_quarto.yml`)

- **`index.qmd`** (the site's landing page, says "updated 10.02.26"):
  - Math is described as "almost done, only Statistics and Information Theory left". The sidebar now has 31 math modules, statistics (21-27) and information theory (28-29) included.
  - Machine Learning: "we start after the math block". The sidebar now has 13 ML chapters (regression, main concepts, classification, trees, interpretability, feature engineering, classic methods, time series, clustering, dimensionality reduction, neural networks, CNNs, RNNs).
  - No mention of the LLM part (tokenization, decoding, tools and agents, RAG).
- **`README.md`** (GitHub landing page):
  - "### 4. Machine Learning (6 chapters): Not started yet". There are 13 chapters.
  - Lists 26 math modules; the sidebar has 31.
  - No LLM section.
- **`_quarto.yml`:** `llms/10_attention/attention.qmd` exists (about 660 words) but is not in the LLM part of the sidebar. Check whether it should be.

## What to do

Rewrite the course-structure sections of `index.qmd` and `README.md` from the current `_quarto.yml`, keep the Armenian of `index.qmd` in Hayk's style (armenian-style-guide skill), update the "updated on" date, run `non_essential/check_links.py` before pushing.

**Handled 2026-12-24:** status section of `index.qmd` and the course structure in `README.md` brought up to `_quarto.yml`. `attention.qmd` stays out of the sidebar: its own first lines call it an unreviewed preview without videos.
