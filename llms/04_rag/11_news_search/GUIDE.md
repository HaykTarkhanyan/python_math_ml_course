# Which file, when

The code follows the path of the data, one file per step. All files are in `src/news_search/`.

```text
ONCE, BEFORE ANY QUESTION                                 FOR EVERY QUESTION

articles                                                  question
   |  data.py        read the files                          |  embedding.py    question -> vector
   |  eda.py         how long, how many, from when           |  search.py       words, meaning, or both
   |  chunking.py    article -> chunks                       |  reranking.py    a careful second look
   |  embedding.py   chunk -> vector (done, needs a GPU)     |  prompt.py       hits -> the text the model reads
   |  store.py       everything into Weaviate                |  llm.py          the answer
   v                                                         v
Weaviate  ------------------------------------------->    answer with sources

evaluate.py checks the search.  agent.py lets the model do the searching.  pipeline.py ties the search steps together.
```

## In class

| Part of the session | Open | Look for |
|---|---|---|
| Look at the articles, token counts | `eda.py`, `tokens.py` | `count_articles`, `share_too_long`, the two kinds of tokens |
| Cut articles into chunks | `chunking.py` | the picture of a chunk at the top, then `chunk_article`, then `pack_paragraphs` |
| The test questions and the scores | `evaluate.py` | `score_question`, ten lines |
| Weaviate | `store.py` | `create_collection`, then `fill_collection` |
| Keyword search | `search.py`, `store.py` | `keyword_search`; `word_starts` for Armenian endings |
| Search by meaning | `embedding.py`, `search.py` | `embed_questions` and its "query: ", then `vector_search` |
| Hybrid search | `search.py` | `hybrid_search`, its `alpha` and `fusion` |
| Reranking | `reranking.py` | `rerank` |
| Prompt assembly | `prompt.py` | `assemble` first, then the five functions it calls |
| The answer and its sources | `llm.py`, `prompt.py` | `call_model`, `cited_sources` |
| The agent | `agent.py` | `TOOL_SCHEMAS`, then `run_agent` |

## Later, when you want to ...

| I want to ... | Open |
|---|---|
| change a model, a limit, the number of articles in the prompt | `config.py` |
| change how articles are cut | `chunking.py`, then embed the chunks again: old vectors belong to old chunks |
| change what the model is told | `RULES` in `prompt.py`, `SYSTEM_PROMPT` in `agent.py` |
| add a field to filter by, such as the news outlet | `create_collection` and `chunk_to_object` in `store.py`, `date_filter` in `search.py` |
| know why an answer is bad | print the hits (`pipeline.find`), then the prompt (`prompt.assemble`), and only then blame the model |
| know what I spent | `news-search cost`, or `logs/calls.jsonl` written by `ledger.py` |
| see small examples of what a function does | `tests/`, for example `tests/test_chunking.py` |
| run something without a notebook | `cli.py` |
