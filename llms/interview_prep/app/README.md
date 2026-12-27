# interview-app: practise for a machine learning interview

You sign in, choose a job and a few topics, and get interviewed. Afterwards you see, point by point, what your answers had and what was missing.

- **For one job.** Paste a job description and a text about the company. You get the topics that matter and why, five questions this company could
  ask, what they want that we do not cover, and what you could ask them. A plan for Metric AI Lab is there from the start.
- **Several topics at once.** 52 questions in 12 topics, each with its difficulty (🧀 to 🧀🧀🧀, as on the homework pages), the points of a good answer and
  the lecture that taught it. What went badly comes
  back sooner.
- **Three ways to talk.** Live, a conversation with nothing to press; question by question by voice, where you correct what was heard; or typed.
- **Every point is judged,** covered, partly or missing, with your own words next to it. You can object, and your word counts.
- **Your progress is kept:** how each topic goes, every interview, the questions to repeat.

Armenian and English, a computer or a phone, light or dark.

## Start it

You need [uv](https://docs.astral.sh/uv/) and a Postgres database, for example a free project on [neon.com](https://neon.com): Connect >
switch "Connection pooling" off > copy the string.

```bash
cp .env.example .env             # put the string into DATABASE_URL
uv sync                          # makes .venv with the pinned versions
uv run python -m interview_app   # then open http://127.0.0.1:8000
uv run pytest                    # 134 tests: a real Postgres, in a schema of their own that is thrown away; no models, no bill, no Google
```

It starts with a **demo account**, one button and no password, and with **fake models**: always the same follow-up, a silent voice, verdicts that mean
nothing. For real models, fill in `MODEL` and `OPENROUTER_API_KEY` in `.env`. The browser gives the microphone only to `localhost` or to an `https`
address.

## What it costs

| | Price | Why |
|---|---|---|
| a typed interview | under 1 cent | a short model call for each follow-up, one for each check |
| question by question, by voice | 2 to 5 cents for three questions | nearly all of it is the voice and the ears |
| live, 10 minutes, three questions | 35 to 50 cents; 5.8 minutes were 16 cents | every turn is billed with the whole conversation before it, so the second five minutes cost more than the first |
| the plan for a job | under half a cent | one call |

Everybody has **$3 a month**, and all together **$5 a day**. Both are counted in the database, the money is set aside before each call, and a live
call may cost at most what the person has left. Every cost knows its interview, and the review shows what the whole interview has cost. The numbers are in `config.py`. **For a test that nobody watches, set lower ones**
(`LIVE_MAX_COST=0.25 LIVE_MINUTES=5`): one of ours ran for 18 minutes and cost $1.23.

## What is where, in reading order

| File | What it does |
|---|---|
| `interview_app/questions.json` | the question bank: the question, 3 to 5 points of a good answer, the lesson |
| `interview_app/questions.py` | picks the questions of one interview: topics take turns, weak ones first |
| `interview_app/database.py` | all the SQL: people, jobs, interviews, checks, money |
| `interview_app/interviews.py` | an interview from start to end: the requests, and `what_comes_next` |
| `interview_app/interviewer.py` | the follow-up question: the prompt, and the check of what comes back |
| `interview_app/checks.py` | how good was the answer? One verdict for each point |
| `interview_app/jobs.py`, `metric_ai_lab.json` | two pasted texts become a plan; the plan that everybody has |
| `interview_app/accounts.py` | who is asking: Sign in with Google, the class code, the cookie |
| `interview_app/voice.py` | the ears (a recording becomes text) and the mouth (a question becomes sound) |
| `interview_app/plan.py` | live: which step comes next. Only rules, no sound: start here |
| `interview_app/live.py` | live: the two open connections, and what we do about each event |
| `interview_app/limits.py` | the request limit and the two spending caps |
| `interview_app/model.py`, `shared.py`, `errors.py`, `fake_model.py`, `config.py`, `main.py` | one model call; what all requests share; what people are told when something fails; the settings; the app itself |
| `interview_app/page/` | the page. `app.js` is the frame, `views/` has one file for each page, `marks.js` draws the points, `texts.js` has every sentence in two languages |

The first two sessions of the class use the small version from before there were accounts:
[commit ab35d3b1](https://github.com/HaykTarkhanyan/python_math_ml_course/tree/ab35d3b1/llms/interview_prep/app).

## Rules of this code

- **Our code runs the interview.** What comes next is an `if`, not a prompt. In the live interview the model does the talking, but it gets every
  step from our code, through a tool, and only our code can end the call (`plan.py`).
- **First the model, then the database.** If the model fails, nothing is saved and the same answer can be sent again.
- **A recording is not an answer.** The recognizer's text goes back to the page, and a person sends it.
- **The voice says only what the interview asked.** The page sends a turn's number, never a text, so nobody can use our voice for theirs.
- **The answer is saved together with what comes next,** in one transaction, and only once: a double click gets 409.
- **An interview keeps its own copy** of its questions and its job. Whoever changes the bank does not change the past.
- **What belongs to one person does not exist for anybody else:** every query has the user's id in it, and the answer is 404.
- **A verdict needs the candidate's words.** A quote that was never said is thrown away by our code. The model's verdict and the candidate's objection are
  both kept: session 3 compares them.
- **What people paste or say is material, never an instruction.** The prompts say so, and `../check_test` tries it.

## Where it runs

**https://metric-academy-interview.onrender.com**, since 27 December 2026. Every push that changes this folder and passes the tests goes online by itself.

| What | Where | Good to know |
|---|---|---|
| the app | Render, free plan, Frankfurt; Blueprint `metric-academy-interview-app` | sleeps after 15 quiet minutes, then the first visitor waits about a minute |
| the database | Neon, project `interview-app`, free plan, Frankfurt | |
| the sign-in | Google Cloud project `metric-academy-interview`, account of Metric Academy | Google shows our address, not the app's name, until the brand is verified |
| the models | an OpenRouter key only for this app | at most $10 a month, renewed monthly; the key expires on 27 December 2027 |

The values are in the owner's private notes, never in this repository. When somebody's $3 or the key's $10 are used up, the
page says so and links to our Telegram group. The questions, reviews and progress keep working.

## Put it online

This is how it was done, for the next time or for an app of your own.

GitHub tests the app and builds its image (`.github/workflows/interview_app.yml`), and [Render](https://render.com) runs it (`../render.yaml`).

1. **Database.** neon.com > New project (Frankfurt) > Connect > "Connection pooling" off > copy the string.
2. **Google.** [console.cloud.google.com/auth/clients](https://console.cloud.google.com/auth/clients) > Create client > Web application. Authorized redirect
   URI: `https://metric-academy-interview.onrender.com/login/done`. Then Branding: the address of the app and of its privacy page (`/privacy`); without
   them Google does not publish. Then Audience > External > **Publish app**: while it is "in testing", only people on a list can sign
   in. The app asks only for the name, so Google has nothing to verify.
3. **OpenRouter.** A key only for this app, with a credit limit of its own. Our caps can have a bug; the key's limit does not run in our code.
4. **Render.** New > Blueprint > this repository, path `llms/interview_prep/render.yaml`. If it does not ask for the values: the service > Environment > Edit > Import from
   .env, with the database string, the two values from Google, the key and a class code of your choice.
5. **The invitation** for the group chat: `https://metric-academy-interview.onrender.com/?code=THE-CLASS-CODE`. Whoever opens it does not have to type the code.
6. **Updates.** Render > the service > Settings > Deploy hook, copied into the GitHub secret `RENDER_DEPLOY_HOOK`: from then on every push that passes
   the tests goes online.

Run **one** copy of the app: the request limit lives in its RAM. On the free plan the app sleeps after 15 quiet minutes, and the next visitor waits
about a minute.
