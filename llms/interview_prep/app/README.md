# interview-app: a mock ML interview on a web page

There are two kinds of interview:

- **Live:** a conversation, with nothing to press. An AI interviewer greets you, asks about a project of yours, goes through five questions,
  digs into what you say, lets you ask something, and ends with feedback. You can interrupt it at any time. It wraps up after 25 minutes at the latest.
- **Question by question:** three questions, each with one follow-up about what **you** said. You speak or type; what you said appears as text,
  and you correct it before you send it.

At the end both show what a good answer contains, with a link to the lesson. The text is saved in Postgres, the sound is not. There is no
score yet.

## Start it

You need [uv](https://docs.astral.sh/uv/) and a Postgres database, for example a free project on [neon.com](https://neon.com): Connect >
switch "Connection pooling" off > copy the string.

```bash
cp .env.example .env             # put the string into DATABASE_URL
uv sync                          # makes .venv with the pinned versions
uv run python -m interview_app   # then open http://127.0.0.1:8000
uv run pytest                    # 67 tests: a real Postgres, in a schema of their own that is thrown away; no models, no bill
```

It starts with **fake models**: the same follow-up every time, a silent voice, and ears that always hear the same sentence. For real ones,
fill in `MODEL` and `OPENROUTER_API_KEY` in `.env`. The browser gives the microphone only to `localhost` or to an `https` address.

## What an interview costs

| Kind | Price | Why |
|---|---|---|
| typed | under 1 cent | one short model call for each follow-up |
| question by question, by voice | 2 to 5 cents | nearly all of it is the voice and the ears. A question that was read once is kept in `sounds/` and is free the next time |
| live | about 1 cent a turn, slowly rising; two questions in 4.3 minutes were 13 cents | every turn is billed with the whole conversation before it |

Limits, all in `config.py`: the live interviewer wraps up after 25 minutes or at $1.20, and everybody together may spend $5 a day. **For a test
that nobody watches, set lower ones** (`LIVE_MAX_COST=0.25 LIVE_MINUTES=5`): one of ours ran for 18 minutes and cost $1.23.

## What is where, in reading order

| File | What it does |
|---|---|
| `interview_app/questions.json` | 23 questions in Armenian and English, what a good answer contains, the lesson |
| `interview_app/questions.py` | picks the questions of one interview |
| `interview_app/database.py` | all the SQL: an interview, and what was said in it |
| `interview_app/main.py` | the requests (start, answer, read; the question's sound, a recording; the live call), and `what_comes_next` |
| `interview_app/interviewer.py` | the prompt, the one model call, and the check of what comes back |
| `interview_app/voice.py` | the ears (a recording becomes text) and the mouth (a question becomes sound) |
| `interview_app/plan.py` | live: which step comes next, and when the feedback is due. Only rules, no sound: start here |
| `interview_app/live.py` | live: what the model is told, the two open connections, and what we do about each event |
| `interview_app/page/` | the page: `index.html` (what is on it), `texts.js` (every sentence, in two languages), `interview.js` (what it does), `live.js` and `microphone.js` (the call), `sound.js` (play and record), `style.css` |
| `interview_app/errors.py` | what the visitor is told when something fails |
| `interview_app/limits.py`, `fake_model.py`, `config.py` | from the shipping lesson's template (`llms/08_shipping/app`) |

## Five rules of this code

- **Our code runs the interview.** What comes next is an `if`, not a prompt. In the live interview the model does the talking, but it gets every
  step from our code, through a tool, and only our code can end the call. When the model had the plan, it skipped a question and forgot the
  feedback. The tool also gives nothing out while a question is unanswered: a rule in the prompt was not enough for that (`plan.py`).
- **First the model, then the database.** If the model fails, nothing is saved and the same answer can be sent again.
- **A recording is not an answer.** The recognizer's text goes back to the page, and a person sends it.
- **The voice says only what the interview asked.** The page sends a turn's number, never a text, so nobody can use our voice for theirs.
- **The answer is saved together with what comes next,** in one transaction, and only once: a double click gets 409.
