# The data (not in git)

The articles, their vectors and the staff questions belong to Infocom, so git ignores everything in this folder except
this file. The instructor builds `news_data.zip` with `scripts/build_data.py` and shares it directly.

| File | What is in it |
|---|---|
| `articles.jsonl.gz` | the 20,546 full articles, August 2025 to the first days of August 2026: link, headline, date, text |
| `chunks.jsonl.gz` | the 25,797 chunks they were cut into, with their token counts. Two more articles have chunks but were deleted from the site since |
| `vectors.npy` | one ATE-2-large vector per chunk, same order, 1,024 numbers each, 16-bit floats |
| `questions.json` | 66 questions with the articles that answer them: 46 from Infocom's staff, 20 curated |

On Colab, upload `news_data.zip` when the notebook asks for it.
