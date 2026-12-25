# news-search

Search a year of Armenian news (20,548 Infocom articles) in Weaviate, answer questions with sources, and hand the search
to an agent. This is the project of video 11.

**Which file to open when: see [GUIDE.md](GUIDE.md).**

**Status:** taught on 24 Dec 2026, from saved runs made on a laptop. Two things were never done: the reranker was not scored
(it needs a GPU), and the Colab cell of notebook 2 was not tried.

## What is in the folder

| Folder | What is in it |
|---|---|
| `src/news_search/` | the code, one file per step |
| `notebooks/` | the walk through the code, in the order of the lesson |
| `tests/` | small examples of what each function does; no network, no GPU |
| `data/` | the articles, chunks, vectors and questions, not in git (see `data/README.md`) |
| `scripts/` | makes the data files, instructor only |

## Run it

```bash
uv sync                  # the small packages, no PyTorch
uv run pytest            # about 30 s the first time
```

- **Notebook 1** (articles, token counts, chunking) runs anywhere: no GPU, no paid calls, about 3 minutes.
- **Notebook 2** (search, prompt, answers, agent) needs Weaviate, ATE-2 (a 2.2 GB download) and an OpenRouter key:
    - **Colab:** choose a T4 GPU and run the first cell, it sets everything up.
    - **Linux or macOS:** it starts Weaviate by itself.
    - **Windows:** Weaviate cannot run inside Python there. Start `scripts/run_weaviate.py` in WSL first.
- **Only the reranker** needs a GPU. Without one, notebook 2 reads its saved scores from `data/rerank_scores.json`.
