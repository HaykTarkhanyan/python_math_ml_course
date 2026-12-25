# interview-app: a mock ML interview on a web page

You get three questions. After each answer comes one follow-up about what **you** said. Everything is saved in Postgres, and at the end you
see what a good answer contains, with a link to the lesson. This is the state at the end of project session 1: typed, no voice, no score.

## Start it

You need [uv](https://docs.astral.sh/uv/) and a Postgres database, for example a free project on [neon.com](https://neon.com): Connect >
switch "Connection pooling" off > copy the string.

```bash
cp .env.example .env             # put the string into DATABASE_URL
uv sync                          # makes .venv with the pinned versions
uv run python -m interview_app   # then open http://127.0.0.1:8000
uv run pytest                    # 23 tests: a real Postgres, in a schema of their own that is thrown away; no model, no bill
```

It starts with a **fake model** that always asks the same follow-up. For a real one, fill in `MODEL` and `OPENROUTER_API_KEY` in `.env`.
`openai/gpt-6-luna` takes about 3 s and a hundredth of a cent per follow-up.

## What is where, in reading order

| File | What it does |
|---|---|
| `interview_app/questions.json` | 20 questions in Armenian and English, what a good answer contains, the lesson |
| `interview_app/questions.py` | picks the questions of one interview |
| `interview_app/database.py` | all the SQL: two tables, three functions |
| `interview_app/main.py` | the three requests (start, answer, read), and `what_comes_next`: the order of the interview |
| `interview_app/interviewer.py` | the prompt, the one model call, and the check of what comes back |
| `interview_app/page/` | the page: `index.html` (what is on it), `texts.js` (every sentence, in two languages), `interview.js` (what it does), `style.css` |
| `interview_app/errors.py` | what the visitor is told when something fails |
| `interview_app/limits.py`, `fake_model.py`, `config.py` | from the shipping lesson's template (`llms/08_shipping/app`) |

## Three rules of this code

- **Our code runs the interview, the model writes one sentence.** What comes next is an `if`, not a prompt.
- **First the model, then the database.** If the model fails, nothing is saved and the same answer can be sent again.
- **The answer is saved together with what comes next,** in one transaction, and only once: a double click gets 409.
