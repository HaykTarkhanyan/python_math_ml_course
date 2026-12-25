# Video 11 - RAG practical: search a year of news (as taught, 2026-12-24)

**Status:** taught 2026-12-24 from the saved notebooks. DECISIONS #142. The code, the notebooks and a guide to the files are in
`11_news_search/`.

**Notebook 1, `1_articles_and_chunks`:** one article; ATE-2's tokens against the chat model's; the archive in numbers and what
the 512-token limit would lose; chunking step by step on a small article, then a real one; our chunks against blind cuts.

**Notebook 2, `2_search_and_answer`:**

1. The model alone
2. The test: 46 real staff questions, hit@10, recall@10, MRR
3. Weaviate: the collection, loading 25,797 chunks
4. Search by words (BM25), whole words and first 5 letters
5. Search by meaning (ATE-2), the "query: " prefix, a date filter
6. Hybrid: two ways to merge, two weights
7. The reranker: explained, its ceiling computed, not scored
8. The prompt, piece by piece: one chunk per article, budget, order, format, rules, the whole text
9. The answer and its sources; one article only; a question from outside the archive
10. The agent with `search_news` and `read_article`, against a single search

**What the numbers said:** search by meaning is far ahead of search by words (hit@10 0.78 against 0.37), and no hybrid beat it.
The model's best answer was correct, well cited and incomplete, because two relevant articles stood at places 8 and 9 and the
prompt takes six.

**Rebuild:** `py_src/build_news_search_nb1.py` and `build_news_search_nb2.py` (`--markdown-only` for text changes).
**Tests before the outline:** `archive/2026-12-24_practical_premise/`.
