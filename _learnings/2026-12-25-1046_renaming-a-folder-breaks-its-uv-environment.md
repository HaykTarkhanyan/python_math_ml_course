# Renaming a folder breaks the uv environment inside it, and deck.out is LaTeX's own file

**1. The environment.** After `llms/04_rag/12_news_search/` became `11_news_search/`, `uv run pytest` said
`error: uv trampoline failed to canonicalize script path`, although `uv sync` had just reported nothing to do. The small `.exe` files
in `.venv/Scripts` hold the absolute path of the old folder. `uv sync --reinstall` writes them again (from the cache, no downloads).

**2. The decks.** `pdflatex deck.tex > deck.out` gave 5 errors and one extra page in six decks that were fine. `deck.out` is where
hyperref keeps the bookmarks, so the second pass read the screen output of the first. Send the screen output anywhere else.
