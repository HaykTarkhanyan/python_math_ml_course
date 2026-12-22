# Video 16 - Shipping it: outline (deck `16_shipping`, template `app/`)

**Status:** built 2026-12-22 without an interview (the instructor asked for independent work). The choices are written below, one
reason each. Open for him: Q113-Q118. Waiting: a Docker build (red TBDs), the host.

**The one idea:** the agent does not change. What is new is a door that can say no: to a crowd, to a stranger, to a bill.

Evidence labels: **measured** (raw rows in `results/`), **by hand**, **cited** (page and date on the slide), **illustration**, **waits**.

## Deck, frame by frame

| Section | Frame | Evidence |
|---|---|---|
| Cold open | It works on my laptop: predict the last visitor's wait | |
| | Same agent, same laptop, one word different | measured, `v16_load.json` |
| 1. From a notebook to an address | What the notebook did for you | illustration |
| | The parts | illustration |
| | The contract; The door | code from `app/` |
| | The page | screenshot of the running app |
| | What is an address? | cited |
| 2. Thirty people at once | One word (`async def` against `def`) | cited |
| | How long does the last one wait? | measured |
| | The host asks: are you alive? | measured, cited |
| | What the health check must not do | by hand |
| | How many places? | measured, `v16_limits.json` |
| | And with a real model? | measured, `v16_crowd.json` |
| 3. The key | Predict: where can a stranger find your key?; Four leaks and one home | illustration |
| | Deleted is not gone | measured, `v16_leak.json` |
| | When a key is out | cited |
| 4. The bill | What one question costs | measured, `v16_real.json` |
| | One careless loop, by hand | by hand, from measured prices |
| | What stops it? | illustration |
| | A cap that really refuses; Predict: 30 people and the last half cent | measured, `v16_cap.json` |
| | The cap that forgets | measured, cited, by hand |
| | Who pays for a call that broke? | from the installed `openai` source |
| 5. The public can type anything | Six questions we did not plan for | measured, `v16_misuse.json` |
| | The limit that believes what it is told; And a whole class is one address | measured, `v16_limits.json` |
| | The answer is not your text either | code |
| 6. "Works on my machine" | Send the folder to a friend; Image and container; The recipe | illustration, code; **not built** |
| | Predict: you change one comma | cited, illustration |
| | How big is it? | cited, computed from `uv.lock`; own image **waits** |
| | What must stay outside; Build it, run it, look inside; Do you need Docker at all? | cited |
| 7. Where to run it for free | Free hosts, December 2026 | cited |
| | What free means, by hand | by hand, cited |
| | Does our app fit? | measured, `v16_size.json` |
| | Six steps to an address | cited |
| 8. When you are not looking | One question, one line | measured |
| | Three suspects; One line | measured, `v16_crowd.json`, `v16_tooltime.json`, `v16_new_connection.json`, `v16_connections.json` |
| | Fast is not a property of a model | measured, `v16_real.json`, `v16_crowd.json` |
| | What not to write down; Every failure has three faces | the app's tests |
| | Before you send the link; Recap; Next: LLM-3 | |

## Content choices

| Choice | Reason |
|---|---|
| The agent of video 05, not the RAG app | no index to ship, one key, live tools that really fail; students know its loop by heart |
| A repository template, no notebook | the topic is the thing that is left when the notebook is closed |
| One plain HTML page instead of Streamlit | one process and one port, which is what a free host gives; Streamlit stays as an option on the page frame |
| Request limit and budget written by hand, about 60 lines | they are the lesson; the usual package (slowapi) is new to the course and has no budget |
| A fake model with the same interface | every failure can be tested, and the class can load-test for free |
| Money is reserved before each call | the simple version let 30 visitors spend 6 times the cap |
| One retry of our own after a 429, none inside the `openai` client | our first real run lost 2 of 24 questions to a busy host; a refused call is free, a hidden retry may not be |
| No question text in the log | nothing to leak; the price (no way to see why an answer was bad) is on the slide |
| Docker after the running app, built up from "send the folder to a friend" | students have never seen it, and this app does not strictly need it: the deck says so |
| Homework in its own file, not in the deck | `ml/SLIDE_STYLE.md`; it can move to the website page later |
| Next box: LLM-3 | end of the industry block (DECISIONS #120) |

## What the measurements changed

The plan before the measurements, and what came out:

1. **"One careless loop is a disaster" is true only for some models.** A question costs $0.00014 with GPT-6 Luna and $0.0033 with GPT-6.1 Sol. The bill
   section now shows both, and says plainly that a small model costs cents.
2. **The slow part was our own tool code, after two wrong suspects.** 40 of 216 real questions took over 12 s; in 38 of them a tool had failed, so it was
   not the model. The first log could not show that (one question took 39 s, reason unknown), so it got `model_seconds`, `tool_seconds` and the name of
   the failure. Then the weather service was blamed: a shorter timeout changed nothing (32 of 100 questions with a failed tool, before and after). Tested
   outside the app, a new connection from Python took 5.5 s, `curl` 0.6 s and an open connection 0.1 s. The tool opened a new connection for
   every request; one `requests.Session` cut the tools' part from 1.6 to 0.4 s and the failures from 4 of 80 to 0 of 80. This became section 8.
   (A fifth round of that test was lost: the server process disappeared, reason unknown. A first run of the timeout test overlapped with figure drawing
   and is kept apart as `v16_tooltime_run1.json`.)
3. **No retries was the wrong default.** Two of the first 24 questions were lost to a busy host (429). The app now asks once more, and the cap sees it.
4. **A pinned host is for experiments.** The template's `MODEL_HOST` is empty by default. In the crowd test the pinned and the free choice did not
   differ (0 retries in 216 questions), so this rests on the two lost questions above, not on a comparison.
5. **The cheapest model answered in the wrong language.** gpt-oss-120b answered an English question about Gyumri once in Armenian and twice in
   Turkish; Luna and Sol did not (3 and 1 tries). It also stated that Ararat is 16 km from Yerevan. Hence Q118.
6. **Showing the answer as plain text shows the stars, too**: the models wrote `**-9.3 C**`. The prompt now asks for no Markdown. The real-model
   table was measured before this line was added.
7. **Speed does not rank the models.** gpt-oss-120b needed a middle of 9.3 s for its part at 22:47-22:56 and about 3 to 4 s at 23:13-23:18. The deck
   shows the picture and then takes the ranking back.
8. **`async def` does not make a queue.** The plan expected waits of 3, 6, 9 ... 90 s. Nobody was served early: the first of 30 answers came after 24,
   45 and 75 s in the three runs, because the one thread had no moment to send what was ready.
9. **A crowd reads our tool's bug.** 12 failures were a `KeyError`: the service had sent an error and our code read it as a forecast. The tool now checks
   the status first.
10. **The laptop was busy the whole evening** (62 to 100% CPU, other jobs of the user), so seconds are a little too long. Counts (answered, refused,
    dollars) are not affected.

## Open questions for the instructor

| | Question | Options (recommended first) | Why it is his |
|---|---|---|---|
| **Q113** | Which host does the public demo use? | (a) **Render**: no card, Python or Dockerfile, Frankfurt, sleeps after 15 min; (b) Railway: no card, \$5 of use a month, picks the region itself, and a new account that it cannot verify gets restricted network access; (c) Google Cloud Run: card needed, he has an account; (d) Hugging Face PRO, \$9 a month | students will copy it, and the link lives on slides and in projects |
| **Q114** | A live public deploy in class? | (a) **deploy the day before, in class show the six steps on a second service and open the finished one**; (b) fully live; (c) no public address, only 127.0.0.1 | a build and a cold start of a minute or more in front of the class |
| **Q115** | Which key pays for the public demo? | (a) **a new OpenRouter key only for this, credit limit \$1, deleted after the class**; (b) the course key with a daily limit | money, and a key on somebody else's computer |
| **Q116** | Where is the first Docker build made? | (a) **GitHub Codespaces**, free and no RAM needed here; (b) this laptop, with other programs closed; (c) the host builds, and we read its log | it fills the three TBDs |
| **Q117** | Where does the template live? | (a) **its own public GitHub template repository, after he has read it**; (b) only here, in `llms/08_shipping/app` | a public repository and links to it are hard to take back |
| **Q118** | The template's default real model | (a) **`openai/gpt-6-luna`**; (b) `openai/gpt-oss-120b`, 2 times cheaper; (c) another | a model is his choice (see "What the measurements changed") |

## Docker: the commands to run later

From `llms/08_shipping/app`, with Docker running (Docker Desktop asks for 8 GB of RAM in the machine):

```bash
time docker build --no-cache -t agent-app .                # TBD 1: the first build
docker image ls agent-app                                  # TBD 2: the size
printf '\n' >> agent_app/index.html
time docker build -t agent-app .                           # TBD 3: after a small change; undo it with: git checkout agent_app/index.html
docker run --rm agent-app ls -a /app                       # expected: .venv agent_app logs pyproject.toml uv.lock, and no .env
docker run --rm agent-app id                               # expected: visitor, not root
docker run --rm -d --name agent -p 127.0.0.1:8000:8000 agent-app
curl http://127.0.0.1:8000/health                          # {"ok":true}
docker stats --no-stream agent                             # RAM on Linux
docker stop agent
```

Checked without a build: the tags `python:3.14-slim-trixie` and `ghcr.io/astral-sh/uv:0.13.9` exist; `uv.lock` is up to date with
`pyproject.toml` (`uv lock --check`); every one of the 29 packages has a Linux wheel for Python 3.14, so nothing has to be compiled; the
start command, `HOST` and `PORT` work outside Docker.

## Sources (all read 2026-12-22)

- **Render:** [free](https://render.com/docs/free), [docker](https://render.com/docs/docker), [web services](https://render.com/docs/web-services),
  [health checks](https://render.com/docs/health-checks), [regions](https://render.com/docs/regions),
  [bandwidth](https://render.com/docs/outbound-bandwidth), [FAQ](https://render.com/docs/faq), [logs: 7 days on the free
  plan](https://render.com/docs/logging). "No credit card is required": Render's own
  [article of 23 April 2026](https://render.com/articles/platforms-with-a-real-free-tier-for-developers-in-2026); the docs pages do not mention a card.
- **Railway:** [free plan](https://docs.railway.com/pricing/free-plan), [Dockerfiles](https://docs.railway.com/builds/dockerfiles).
  **Streamlit:** [status](https://docs.streamlit.io/deploy/streamlit-community-cloud/status),
  [limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).
- **Hugging Face:** [Spaces overview](https://huggingface.co/docs/hub/spaces-overview), [pricing](https://huggingface.co/pricing).
  **Google:** [Cloud Run pricing](https://cloud.google.com/run/pricing), [free programme](https://docs.cloud.google.com/free/docs/free-cloud-features),
  [scaling to zero](https://docs.cloud.google.com/run/docs/about-instance-autoscaling).
- **Koyeb:** [instances](https://www.koyeb.com/docs/reference/instances), [FAQ: card and \$29 hold](https://www.koyeb.com/docs/faqs/pricing).
  **Fly.io:** [pricing](https://docs.fly.io/about/pricing). **AWS App Runner:** closed to new customers (`../07_cloud_platforms/CLOUD_PLAN.md`, D3).
- **GitHub Codespaces:** [what it is](https://docs.github.com/en/codespaces/about-codespaces/what-are-codespaces),
  [free hours](https://docs.github.com/en/billing/concepts/product-billing/github-codespaces),
  [Docker in the default image](https://github.com/devcontainers/images/tree/main/src/universal).
- **Docker:** [cache](https://docs.docker.com/build/cache/), [context and .dockerignore](https://docs.docker.com/build/concepts/context/),
  [secrets](https://docs.docker.com/build/building/secrets/), [Windows install](https://docs.docker.com/desktop/setup/install/windows-install/).
  **uv:** [Docker guide](https://docs.astral.sh/uv/guides/integration/docker/).
- **FastAPI:** [async](https://fastapi.tiangolo.com/async/), [Docker](https://fastapi.tiangolo.com/deployment/docker/).
  **Uvicorn:** [settings](https://github.com/Kludex/uvicorn/blob/main/docs/settings.md).
- **OpenRouter:** [limits](https://openrouter.ai/docs/api_reference/limits), [errors](https://openrouter.ai/docs/api_reference/errors-and-debugging),
  [keys](https://openrouter.ai/docs/api_reference/authentication).

## Not verified

- Everything that needs a Docker build: that the image builds, its size, the two build times, RAM on Linux.
- That Render, Railway or Codespaces accept a new account from Armenia, and that Render asks for no card at sign-up (its own article says so, its docs
  pages do not say it).
- Which address the app sees behind Render's proxy. Render's docs do not describe the header; forum posts contradict each other. Until it is tested on
  the real host, the per-visitor limit there may count everybody together.
- How long Hugging Face lets a free machine run before it sleeps (its page gives no time).
- 60 visitors with `async def` (by hand: 180 s) were not run.
- Three Armenian sentences on the page are new wording: «Մտածում եմ...» while waiting, «Այսօրվա գումարը սպառվել է։ Վաղը նորից եկեք։» at the cap,
  «Խնդիրը պետք է լուծի էջի տերը։» when the key is empty. The lint has no complaint; a native reader should have the last word.

## Files

- `16_shipping.tex` / `.pdf` / `_notes.pdf` (a plain copy until taught), `16_shipping_numbers.tex` (written by `v16_numbers.py`), `16_shipping_HOMEWORK.md`
- `app/`: the template, with its own README, tests, lock file, Dockerfile
- `py_src/`: `v16_measure.py`, `variants.py` (the template with one thing changed), `v16_image_estimate.py`, `v16_numbers.py`, `v16_figs.py`
- `results/`, `fig/`; later `shipping.qmd` (the website page)
