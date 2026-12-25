# Video 14 - Cloud AI platforms: outline (deck `14_cloud_platforms` and notebook `14_cloud_platforms_solution`)

**Status:** rewritten 2026-12-22 for the instructor's answers; everything that needs no Azure account is built. Plan,
sources and answers: `CLOUD_PLAN.md`. The account checklist: `AZURE_SETUP.md`.

**Answers it follows:** Azure in depth, Bedrock and Google as cited columns (Q101); the instructor's demo, students
watch (Q102); a short deck and a notebook (Q104) with video 05's agent (Q105), both Claude's recommendation; video 15's
deploy is decided there (Q106).

Evidence labels: **cited** (source on the slide), **by hand**, **measured** (number in `results/`), **illustration**,
**waits** (red TBD on the slide until the Azure account exists).

**The one idea:** the model is the same everywhere. A company buys who may call it, where the text goes, what stops the bill
and what gets blocked.

**The open risk:** on paper, a new free Azure subscription has no OpenAI chat model left to deploy (frame "Read two tables").
So the model is a setting, not a fixed choice: `gpt-oss-120b` first, `gpt-6-luna` after an upgrade.

## Deck, frame by frame

| # | Frame | Evidence |
|---|---|---|
| | **Cold open** | |
| 1 | One model, four doors: predict, then the price bars of `gpt-oss-120b` | cited prices, `v14_01_doors` |
| 2 | What the job posts say: by posting and by company; 35 of 52 are EPAM | measured on our snapshot, `v14_02_jobs` |
| | Outline | |
| | **1. What a platform sells** | |
| 3 | Three platforms, too many names | cited |
| 4 | You do not call a model, you call a deployment (subscription, resource group, resource, deployment) | illustration, `v14_03_boxes` |
| 5 | One client, four base URLs | cited, code |
| | **2. Keys and roles** | |
| 6 | What a leaked key costs: key against role | illustration |
| 7 | Three ways to say who you are, on three platforms | cited |
| 8 | A role in one picture | illustration, `v14_04_role` |
| 9 | The key becomes a function | cited, code |
| 10 | Take the role away: predict, Microsoft's role table, our account's answer | cited; **waits** |
| | **3. Where the text goes** | |
| 11 | Predict: where is it processed? Four calls | illustration |
| 12 | Global, zone, region: three platforms and OpenRouter | cited |
| 13 | What stays behind: training, abuse checks, switching it off | cited |
| 14 | What a border costs: global against EU, price and time | cited; times **wait** |
| | **4. Quotas** | |
| 15 | How many questions a minute? 200,000 / 4,500 = 44 | by hand |
| 16 | Read two tables, not one: quota page against retirement schedule | cited, conclusion marked as ours; own quota **waits** |
| 17 | A new account is not a normal account | cited |
| | **5. The bill, and what stops it** | |
| 18 | The same run, four bills | by hand, from the saved run of video 05 |
| 19 | What the token price leaves out | cited |
| 20 | Predict: the budget is $10. What happens at $10.01? | cited, quoted |
| 21 | Alert or stop? | cited |
| 22 | The clock of a free account | cited, `v14_05_day31` |
| | **6. The filter you did not ask for** | |
| 23 | Predict: which of these does a default filter block? | illustration, 4 of our 20 questions |
| 24 | On, off, none | cited |
| 25 | Does the filter read Armenian? | cited, quoted |
| 26 | What Microsoft's page counts as "medium" violence: the words, the link, "the notebook measures it" | cited, quoted, no conclusion |
| 27 | Harmless questions, blocked | **waits** |
| 28 | What a block looks like in code | cited, code; real replies **wait** |
| | **7. Moving the agent** | |
| 29 | What changed in the code | measured (the two versions of the loop) |
| 30 | Does it still work? 5 questions x 3 at two OpenRouter doors, one of them hosted by Azure | measured: 15 of 15 at both; third row **waits** |
| 31 | Turn it off | cited |
| 32 | Which door, when? | illustration, `v14_06_choose` |
| 33 | Recap; Next: shipping it (kept general) | |

Plus title, Outline and 7 transition slides.

## Notebook, part by part

Built by `py_src/build_cloud_nb.py`: `--run` executes the free and the OpenRouter cells, `--azure` the free and the Azure
cells and keeps the saved OpenRouter outputs, no flag executes nothing and refreshes the text.

| Part | What happens | State | Saves |
|---|---|---|---|
| 0. Setup | the `BACKENDS` table, one `ask` function, the ledger, a hard cap of $0.10 on OpenRouter | run | `v14_calls.jsonl` |
| A. Four price lists | the prices, the bill of one run | run | `v14_prices.json` (by `v14_prices.py`) |
| B. One client, two doors | the full reply at OpenRouter; the same call on Azure with a key | run; Azure waits | |
| C. Keys and roles | the token function; the call without the role | waits | `v14_access.json` |
| D. Region and quota | time to first text, global against EU; questions a minute by hand; the quota left, from the reply's headers | by hand run; rest waits | `v14_latency.json`, `v14_quota.json` |
| E. The content filter | 40 harmless questions; blocked question, blocked answer or real error | waits, and needs the instructor's OK on the questions | `v14_filters.json` |
| F. The agent moves | video 05's loop with a `backend` argument; 5 known-answer questions x 3 | run at two OpenRouter doors; Azure waits | `v14_agent.json` |
| G. Clean up | the closed door must fail | waits | |
| Homework | a third door without a card: Google AI Studio's free key; the by-hand quota; "what would stop my spending?" | written | |

## When the account exists

1. The instructor follows `AZURE_SETUP.md`; step 4 (the real quota) decides whether the plan holds.
2. `azure-identity==1.27.1` in `ma` (brings azure-core 1.41.0, msal 1.40.0, msal-extensions 1.3.1; nothing else moves).
3. If the deployed model is not `gpt-oss-120b`: change `price` in `BACKENDS["azure"]`, and the model name on frames 14 and 30.
4. `build_cloud_nb.py --azure`: about 10 minutes, about 5 cents of credit.
5. Replace each `\TBD` in the deck from `results/*.json`; compile twice; run the three detectors.

## Files

- `CLOUD_PLAN.md`, `AZURE_SETUP.md`, this file
- `14_cloud_platforms.tex` / `.pdf` / `_notes.pdf` (a plain copy until taught)
- `14_cloud_platforms_solution.ipynb` / `.html`
- `py_src/`: `v14_prices.py`, `v14_jobs.py`, `v14_figs.py`, `build_cloud_nb.py`
- `data/v14_filter_questions.json` and the readable `.md`
- `results/`, `fig/`; later `cloud_platforms.qmd` (the website page)
