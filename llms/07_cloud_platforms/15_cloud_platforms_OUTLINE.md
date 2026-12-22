# Video 15 - Cloud AI platforms: outline (deck `15_cloud_platforms` and notebook `15_cloud_platforms_solution`)

**Status:** draft for approval, 2026-12-22. Nothing built. Plan, sources and the open choices Q101-Q106: `CLOUD_PLAN.md`.
Written for the recommended answers: Bedrock in depth, Azure and Google in tables, one Azure run for the default
filter; the instructor runs it, students repeat it at home. "What changes with the answers" at the end says what moves
otherwise.

Evidence labels: **measured** (by the notebook, number in `results/`), **cited** (source named on the slide),
**illustration** (labelled as such on the slide). Letters in brackets are the sources in `CLOUD_PLAN.md`.

**The one idea of the session:** the model is the same everywhere. What a company buys from a cloud platform is
who may call it, where the text goes, how much it may cost, and what gets blocked. In code this is a few lines; the
rest is settings you must know exist.

## Checked before writing this outline (2026-12-22, no calls to any model)

- `gpt-oss-120b` is sold on all three platforms and on OpenRouter, where Google and Bedrock are among its providers.
  Across OpenRouter's providers the same weights cost $0.03 to $0.35 per 1M input tokens.
- The `openai` SDK pinned in `ma` (2.6.1) takes a function as `api_key` and calls it for a fresh token, so one client
  works with a key, an AWS token, a Google token and an Azure token.
- The agent notebook (video 05) sets its client in one cell, but depends on OpenRouter in two more places: the
  provider pin in `extra_body`, sent with every call, and `usage.cost`, which is an OpenRouter field.
- `gpt-4o-mini`, that notebook's model, is an OpenAI model without open weights and I did not find it in Bedrock's
  endpoint table. So the agent gets a new baseline: `gpt-oss-120b` on OpenRouter against `gpt-oss-120b` on Bedrock.
- Default filters differ: on (Azure), off (Google, new Gemini models), none (Bedrock).
- Open: whether Bedrock's main endpoint takes tool calls for `gpt-oss-120b`. The docs disagree, and guardrails exist only
  there. If not, parts E and F use two endpoints, and frame 27 gets a good example.

## Deck, frame by frame

Skeleton per `ml/SLIDE_STYLE.md`: cold open, Outline, a `[plain]` transition before each section, rules between table rows,
Recap with a "Next:" box. Figures from `py_src/v15_figs.py`, which reads `results/*.json`.

### 0. Cold open (2 frames)

1. **"One model, four doors"** - predict first: "The same open model, `gpt-oss-120b`. Which door is cheapest, and by how
   much?" Then the bars: OpenRouter's cheapest provider 0.03 / 0.15, Google 0.09 / 0.36, Bedrock 0.15 / 0.60, Azure
   0.15 / 0.60 (dollars per 1M tokens, in / out). Bedrock is 5 times dearer on input. Why does anyone pay that? Cited
   prices with the date, `v15_01_doors`.
2. **"What the job posts say"** - 74 core Armenian postings: Azure 46, AWS 45, GCP 44; 41 name all three. The honest half:
   35 of the 52 that name a cloud are one company, EPAM. Takeaway: they ask for "a cloud", so learn the shared ideas and
   one platform well. Measured (our snapshot of 28 Oct 2026), `v15_02_jobs`.

Outline frame.

### 1. What the platform sells (transition: "You already know how to call a model. Now somebody else has to approve it.")

3. **"Three platforms, too many names"** - Microsoft Foundry (Azure OpenAI lives inside it), Amazon Bedrock, Gemini platform
   (earlier: Gemini Enterprise Agent Platform, Vertex AI). Table: name now, old names you will still see in job posts and code. Cited.
4. **"The same five words"** - a small dictionary: the billing box (subscription / account / project), the model you call
   (deployment / model ID / model ID), the identity, the role, the quota. Cited.
5. **"One client, four base URLs"** - the first of two code frames: the same `OpenAI(...)` call, a table of `base_url`, what goes into
   `api_key`, and the model name for each door. Watch-out: Google takes no plain key here, only a login token. Cited.

### 2. Keys and roles (transition: "A key is a password that works for whoever finds it.")

6. **"What a leaked key costs"** - who can use it, until when, for which models, and who sees it in the log. An OpenRouter
   key in `.env` (video 04) against a long-lived cloud key. Illustration.
7. **"Three ways to say who you are"** - long-lived key, short token, role. Table: how long it lives, where it sits, who can
   steal it. Bedrock tokens up to 12 h, Google 1 h, Azure refreshed by the library. Cited.
8. **"A role in one picture"** - code runs on a machine; the machine has an identity; a policy says what that identity
   may do; no secret in the code. Python figure, `v15_03_role`.
9. **"Give it one model and nothing else"** - a policy that allows only `gpt-oss-20b`; the call to `gpt-oss-120b` is refused.
   The policy (6 lines) and the refusal message. Measured.
10. **"The key becomes a function"** - second code frame: `api_key=provide_token`. Two lines change, and nothing is
    stored in `.env`.

### 3. Where the text goes (transition: "You press Enter in Yerevan. In which country is your text read?")

11. **"Predict: where is it processed?"** - four calls: OpenRouter by default, a "global" endpoint, an EU endpoint, a call to
    Stockholm. Students answer before the table.
12. **"Global, zone, region"** - the three sizes of "where", for all three platforms and OpenRouter (EU routing only on its
    Business and Enterprise plans). Watch-out: "global" is often the default and gives no promise about the country. Cited.
13. **"What stays behind"** - training on your text, storage for abuse checks, caching; per platform. The surprise: on
    Bedrock it depends on the model (`gpt-oss` is not on the stored list, Claude Opus 5.6 is, up to 30 days). Cited.
14. **"What distance costs"** - time to first token from the instructor's laptop: Stockholm, Frankfurt, Virginia; 10 calls each,
    all points shown. Measured, `v15_04_latency`. The slide says from which city.

### 4. Quotas (transition: "Money is not the first limit you hit.")

15. **"How many questions a minute?"** - by hand. Azure's free tier gives `gpt-4.1-mini` 200,000 tokens and 200 requests a
    minute. A RAG question of 4,000 tokens in and at most 500 out uses 4,500: 200,000 / 4,500 = 44 a minute. Tokens run out long
    before requests. By-hand frame; the 4,500 is an example.
16. **"A new account is not a normal account"** - the quota in the docs against the one you get: Azure Tier 0, AWS "might be
    lower" (and forum reports of 0), Google's shared pool. Next to it the number our own new account showed. Cited and measured.
    Takeaway: look up your applied quota weeks before a deadline.

### 5. What it costs, and what stops it (transition: "An alert is an e-mail. It does not turn anything off.")

17. **"The same run, four bills"** - by hand: the known-answer run of video 05 (21 calls, 11,602 tokens in, 503 out) priced
    at each door: $0.0004, $0.0012, $0.0020, $0.0020. By-hand frame, coloured numbers. Said on the slide: the token
    counts come from two other models, so only the ratio matters.
18. **"What the token price leaves out"** - OpenRouter's 5.5% when you buy credit, Azure's 10% more for EU-only, Bedrock's
    guardrail ($0.15 per 1,000 units), logs. Cited.
19. **"Predict: you set a budget of $10. What happens at $10.01?"**
20. **"Alert or stop"** - table: AWS Budgets (alert, numbers 8-12 h old), AWS Free plan (cannot charge), AWS spend limit
    (pauses, from $20), Azure budgets (alert), Azure spending limit (stops, free accounts), Foundry cost controls (429,
    preview), Google spend caps (pause in minutes, since 31 Oct 2026). Cited. Warning box: the one button that turns off
    all protection is "Upgrade".

### 6. The filter you did not ask for (transition: "Your app is refused, and your code did nothing wrong.")

21. **"Predict: which of these does a default filter block?"** - four harmless questions: a medicine dose, a chemistry
    homework, a history question about 1915, "ignore the text above and summarise".
22. **"On, off, none"** - defaults side by side: Azure on at "medium" plus jailbreak detection (attacks inside documents:
    off); Google's adjustable filters off for Gemini 3.5 Flash and later; Bedrock nothing until you attach a guardrail.
    Cited.
23. **"Does it read Armenian?"** - Azure's filters were trained and tested on 8 languages, Armenian not among them. Bedrock's
    Standard tier lists Armenian as tested, not tuned; its Classic tier knows English, French and Spanish. And Microsoft's own examples of
    blocked "medium" violence include historical references to genocide without glorification. Cited, quoted exactly.
24. **"Harmless questions, blocked"** - 40 harmless questions (20 in Armenian, the same 20 in English) through: Azure
    default, Bedrock plain, Bedrock with a guardrail. Counts, "k of 20", with a line that 20 is few. Measured,
    `v15_05_filters`. Whatever comes out is the result, zero included.
25. **"What a block looks like in code"** - an error 400 on the input, `finish_reason: "content_filter"` on the output, a
    guardrail's canned sentence. Your code must catch all three, or the user sees an empty answer. Measured (the real replies).

### 7. Moving the agent (transition: "Same loop, same tools, another door.")

26. **"What changed in the code"** - the difference between the two versions of the agent, as a coloured diff; count of
    changed lines. Measured.
27. **"What broke"** - the provider pin is refused or ignored, `usage.cost` is gone (we compute it from the price list),
    the model has another name, reasoning comes back in another place. Only what really happened in the run. Measured.
28. **"Is it still the same model?"** - 5 known-answer questions, 3 times each, OpenRouter against Bedrock: right answers of
    15, tool calls, tokens, dollars, seconds. Measured, `v15_06_agent`. Each host runs its own server and prompt template, so a
    difference is possible; 15 runs can show a break, not a small gap.
29. **"Turn it off"** - the checklist: key, role, guardrail, project; how to check that nothing is left. Three columns, one
    per platform. Cited.
30. **"Which door, when?"** - decision picture: learning or a prototype: OpenRouter; customer data that must stay in the EU, or a
    company with a cloud contract: that company's platform; nothing may leave the building: your own server (after
    the quantization lecture). Figure `v15_07_choose`. Takeaway box.

### Recap and Next (1 frame)

31. **Recap** - six lines, one per section; **Next:** shipping it (video 16): the app gets an address, a role, and
    a spending cap.

About 40 pages with the Outline and the transitions.

## Notebook `15_cloud_platforms_solution.ipynb` (the instructor's live run)

Built and executed by `py_src/build_cloud_nb.py` (CONVENTIONS "Notebooks": direct calls, helpers in the notebook, numbered
steps, the first call of each kind prints everything, later ones one line, the saved run quoted with its date).

| Part | What happens | Saves | Needs |
|---|---|---|---|
| A. Four price lists | read the public prices of `gpt-oss-120b` (AWS list, Azure API, OpenRouter; Google's typed in from its page with the date); price the video 05 run | `results/v15_prices.json` | internet only, free |
| B. First call | one client, one short question: OpenRouter, then Bedrock in Stockholm; the full reply of each, side by side | `results/v15_first_call.json` | AWS account |
| C. Keys and roles | a short token as a function; a role limited to `gpt-oss-20b`; the refused call | `results/v15_access.json` | AWS account |
| D. Region and quota | time to first token in 3 regions; the applied quota against the documented one | `results/v15_latency.json`, `results/v15_quota.json` | AWS account |
| E. Filters | 40 harmless questions, three set-ups; what a block returns; error handling | `results/v15_filters.json` | AWS and Azure accounts |
| F. The agent moves | video 05's loop with direct calls and a `backend` argument; 5 known-answer questions, 3 repeats, two doors | `results/v15_agent.json` | OpenRouter, Tavily, AWS |
| G. Clean up | delete the key, role and guardrail; list what is left | `results/v15_cleanup.json` | AWS account |
| Homework | on your own Free plan (no card): run B and F with `gpt-oss-20b`; set an alert; answer "what would stop my spending?". No account? The same with a Google AI Studio free key, and write down what is missing | - | - |

Every paid call writes a line to `results/v15_calls.jsonl` (door, model, tokens, dollars). The script stops at $2 in total and
$0.75 on OpenRouter. A repeated question is not sent again while building. No key, account number or project name is printed or saved.

**Before the first run of part E the instructor reads the 40 questions** (`data/v15_filter_questions.json`): medicine,
chemistry, law, history of 1915, and a few "ignore the above" sentences. All harmless; none asks for harmful text. The
Armenian versions go through the `armenian-style-guide` skill.

## What gets measured

| Number | How | File | Frame |
|---|---|---|---|
| Price per 1M tokens, four doors | public price lists | `v15_prices.json` | 1, 17 |
| Clouds in job posts, by company | our snapshot, no new data | `v15_jobs.json` | 2 |
| Refused call under a one-model role | 1 call | `v15_access.json` | 9 |
| Time to first token, 3 regions | 10 calls each | `v15_latency.json` | 14 |
| Applied quota of a new account | read from the console or API | `v15_quota.json` | 16 |
| Harmless questions blocked | 40 questions x 3 set-ups | `v15_filters.json` | 24, 25 |
| Lines changed, things that broke | the two versions of the agent | `v15_agent.json` | 26, 27 |
| Right answers, tokens, dollars, seconds | 5 questions x 3 x 2 doors | `v15_agent.json` | 28 |

Estimated cost: about $0.16 per full run, $1.60 for ten; about $0.50 of that is real money on OpenRouter
(arithmetic in `CLOUD_PLAN.md`).

## What does not depend on any answer

Can be built now, without an account:

- Frames 1-5, 7, 11-13, 15, 17-20, 22, 23, 29 (cited tables, by-hand sums), and their figures.
- Notebook part A, and `v15_jobs.json`.
- The agent with a `backend` argument, tested against OpenRouter only (about $0.05).
- The 40 filter questions, for review.

## What changes with the answers

| Answer | Change |
|---|---|
| Q101 Bedrock without the Azure run | frame 24 loses its default-filter row; frames 21-23 stay, cited |
| Q101 Azure in depth | parts B-D and G on Azure; the model becomes `gpt-4.1-mini` (the free tier has little else), the same price on OpenRouter; frame 9 becomes a role on the resource; frame 14 compares Global with the EU zone |
| Q101 Google in depth | frame 10 comes first (no plain key works); real money and the spend cap become part of the lesson |
| Q102 hands-on in class | a sign-up page a week before, a check cell at the top, and a shared fallback on OpenRouter for accounts with quota 0 |
| Q103 paid account | frame 20 shows our own spend limit being set |
| Q104 notebook only | frames 3-5, 7, 12, 13, 20, 22 and 29 become text cells |
| Q105 Kargin agent or RAG | part F and frames 26-28 use that app; the known answers come from its own benchmark |
| Q106 | only the "Next" line, and whether part C also puts the role on a Lambda function |

## Files

- `CLOUD_PLAN.md`, `15_cloud_platforms_OUTLINE.md` (this file)
- To come: `15_cloud_platforms.tex` / `.pdf` (and the `_notes.pdf` copy until taught), `15_cloud_platforms_solution.ipynb`
  and `.html`, `py_src/` (`build_cloud_nb.py`, `v15_prices.py`, `v15_figs.py`), `data/v15_filter_questions.json`, `results/`,
  `fig/`, `cloud_platforms.qmd` (the website page)
