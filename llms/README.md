# llms/ - the LLM part of the course

Moved out of `ml/14_llms/` on 2026-10-28 (instructor: one folder per deck; DECISIONS #102). Folders follow the topics
in teaching order: the tools practical is `03_tools_agents/` (videos 05-06, DECISIONS #117) and holds the Kargin agent
session as `07_kargin_agent/` (video 07, DECISIONS #123); RAG is `04_rag/` (videos 08-11, DECISIONS #119, #143);
`05_` to `08_` are the industry block (voice, vision and documents, cloud AI platforms, shipping: videos 12-15,
DECISIONS #133, #143); from `09_` on, folder NN holds deck LLM-(NN-6). Files inside are named by their video number (`05_tool_calls.pdf`,
`08_rag_retrieval.pdf`); untaught LLM decks keep their `LLMN_` names, and `xx_` marks a deck without a place in the order.

| Folder | Deck | What is in it |
|---|---|---|
| `01_tokenization/` | LLM-1 Tokenization | deck, outline, `tokenization.qmd` (the website page), `fig/`, `py_src/`, `results/` |
| `02_decoding/` | LLM-2 Decoding (taught as video 03: deck `03_decoding.tex`) | same layout, plus `decoding.qmd` (website page) and the API notebook `04_llm_api.ipynb` |
| `03_tools_agents/` | Tools practical, two sessions (videos 05 and 06, taught 2026-11-18) | `tools_agents.qmd` (the website page for videos 05-07), decks `05_tool_calls` and `06_mcp_skills` (+ `_notes.pdf`), notebooks `05_tool_calls_solution.ipynb` and `06_mcp_skills_solution.ipynb`, `server.py`, `tools_lib.py`, `recorder.py`, `skills/`, outline `05_06_tools_agents_OUTLINE.md` |
| `03_tools_agents/07_kargin_agent/` | "Find that sketch": an agent over Kargin Haghordum, a project plus a notebook tour (video 07, taught 2026-11-25) | `sketch_finder/` (a uv project: package, tests, `sketch-finder` command, eval, cost ledger, MCP server, data, results; see its README), notebook `07_kargin_agent_solution.ipynb`, `py_src/` (notebook builder, ArmBench table), `results/armbench_2026-11-24.json`, outline `07_kargin_agent_OUTLINE.md`, `archive/` (the prototype runs) |
| `04_rag/` | RAG, three lectures (videos 08, 09, 10; moved from `ml/ch17_rag/`), and a fourth that was not taught, `xx_rag_advanced` (graph RAG, chunks that lost their context, ColPali, agent memory), drafted 2026-11-27; outline `xx_rag_advanced_OUTLINE.md`, DECISIONS #125-#126; parked sections in `parked/` | decks `08_rag_retrieval`, `09_rag_hybrid_rerank`, `10_rag_generation_eval`, `xx_rag_advanced` (+ `_notes.pdf`), `rag.qmd` (page), `rag_demo.py`, `RAG_CHAPTER_PLAN.md`, `papers/`, `fig/`, `py_src/` (figure scripts keep their `l41_`/`l42_`/`l43_` names), `results/` |
| `04_rag/11_news_search/` | RAG practical: search a year of Infocom news (video 11, taught 2026-12-24) | a uv project, one file per step (`GUIDE.md` says which file when), 34 tests, two notebooks (`1_articles_and_chunks`, `2_search_and_answer`) built by `../py_src/build_news_search_nb1.py` and `nb2.py`; the articles are not in git (`data/README.md`); DECISIONS #142 |
| `05_voice/` | Voice in and out (video 12, taught 2026-12-27) | `voice.qmd` (the website page), deck `12_voice` (+ `_notes.pdf`; its numbers in `12_voice_numbers.tex`), notebook `12_voice_solution.ipynb`, `voice_lib.py`, `livekit_bot/` (own environment), `data/` (40 FLEURS clips, spoken questions and answers), `VOICE_PLAN.md`, `12_voice_OUTLINE.md`; DECISIONS #136 |
| `06_vision_docs/` | Vision and documents (video 13), built 2026-12-22, not taught yet | deck `13_vision_docs`, notebook `13_vision_docs_solution.ipynb`, `vision_docs_lib.py`, `data/` (armstat yearbooks, Wikisource scans), outline `13_vision_docs_OUTLINE.md`, `fig/`, `py_src/`, `results/`; DECISIONS #133-#135 |
| `07_cloud_platforms/` | Cloud AI platforms (video 14), built 2026-12-22 except the parts that need an Azure account | deck `14_cloud_platforms` (red TBDs wait for the account), notebook, `AZURE_SETUP.md` (the instructor's checklist), `data/v14_filter_questions.md`, `CLOUD_PLAN.md`, outline; DECISIONS #137 |
| `08_shipping/` | Shipping it (video 15), built 2026-12-23, not taught yet; the Docker build has never been run | deck `15_shipping`, `app/` (the template students copy: FastAPI, limits, spending cap, tests, Dockerfile), `15_shipping_HOMEWORK.md`, outline with the open choices Q113-Q118; DECISIONS #139 |
| `interview_prep/` | The class project (since 2026-12-25): an ML interview prep platform, built together in class; no date yet | `PLAN.md`, `SESSION_1_OUTLINE.md`, `SESSION_2_OUTLINE.md`, `app/` (since 27 December for real students: Google sign-in, a plan per job, 52 questions, a verdict per point, progress; FastAPI, Postgres; 134 tests; `app/README.md` says how it goes online), `voice_demo.py`, `speech_test/`, `followup_test/`; DECISIONS #144, #145 |
| `09_embeddings_position/` | LLM-3 Embeddings and position | same layout (`long_context_figs.py` also lives here) |
| `10_attention/` | LLM-4 Attention | same layout, plus `attention.qmd` |
| `11_transformer_block/` | LLM-5 The Transformer block | same layout |
| `12_transformers_in_the_world/` | LLM-6 Transformers in the world | same layout; since 2026-12-29 the KV cache section (`py_src/kv_cache_figs.py`, measured numbers in `LLM6_kv_numbers.tex`) and the practical `xx_gpt2_from_scratch_solution.ipynb`: GPT-2 written by hand, with the real weights |
| `13_pretraining/` ... `20_anatomy_2026/` | LLM-7 to LLM-14 | same layout; `13_pretraining/` also holds the practical `xx_tiny_armenian_gpt_solution.ipynb` (a tiny GPT on the 689 surnames of [47]) |
| `00_shared/playground/` | LLM-3 to LLM-6 | `transformer_playground.html`, one standalone interactive page with six figures; built by `build_playground.py` |
| `15_post_training/rl_explained/` | no deck: three reading pages on RL, PPO and GRPO from zero (open `index.html`; DECISIONS #141) | Markdown in `src/`, built and checked with `medical_ai/tools/` and `--site llms/15_post_training/rl_explained`; `src/check_numbers.py` recalculates every number |
| `00_shared/` | used by several decks | `fig/roadmap_*.pdf` (the course map, from `py_src/llm_roadmap.py`), `fig/borrowed/` (3Blue1Brown, paper and Welch Labs stills), `research/`, `sources/`, `archive/` |

The website pages of the theory topics (`embeddings.qmd`, `attention.qmd`, `transformer_block.qmd`, `transformers.qmd`) are drafts, not
registered in `_quarto.yml` until their lesson is taught (DECISIONS #149).

Chapter-level plans sit here at the top: `LLM_CHAPTER_PLAN.md`, `INTERVIEW_QUEUE.md`, `ATTENTION_CHAPTER_PLAN.md`,
`VISION_DOCS_PLAN.md` (video 13, vision and documents; its review in `VISION_DOCS_PLAN_REVIEW.md`).

Working with a deck:

- Compile from inside the deck's folder (the decks load `\input{../../ml/preamble}`), twice:
  `cd llms/01_tokenization && pdflatex -interaction=nonstopmode -halt-on-error 01_tokenization.tex`
- Each deck's `\graphicspath` searches its own `fig/` and `../00_shared/fig/` (plus `borrowed/` where used).
- Figure scripts run from the repo root, e.g. `./ma/.venv/Scripts/python.exe llms/01_tokenization/py_src/tokenization_figs.py`.
  They find their folders relative to themselves (`parents[1]` = the deck folder, `parents[3]` = the repo root).
- `NN_topic_notes.pdf` is the copy the instructor annotates in class. Open that one for the instructor, never the
  clean PDF (see `CLAUDE.md`).
