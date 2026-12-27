# Project session 1: an interview, typed

**Which code?** Since 27 December the app in `app/` is made for real students, with accounts, jobs and progress. This session uses the smaller version
from before that: [commit ab35d3b1](https://github.com/HaykTarkhanyan/python_math_ml_course/tree/ab35d3b1/llms/interview_prep/app)
(`git worktree add ../interview_class ab35d3b1` puts it into a folder of its own). The file names and test counts below are from there.

**Goal:** a full interview on a page, by keyboard, saved in a database. The finished code is in `app/`, which already has the voice and
the live interview of session 2 as well (`voice.py`, `plan.py`, `live.py`; choose "typed" on the page to leave them out); in class it is shown in this order,
and after every step something runs. It is a showcase of how such a project is put together.

| # | Step | File | What runs afterwards |
|---|---|---|---|
| 0 | What we build, in one demo. The spoken version for a minute, then the page | `voice_demo.py`, `app/` | - |
| 1 | **Two tables.** What is worth saving? An interview, and its turns. Why the id is a long random one. (The third table, `lines`, belongs to the live interview of session 2) | `database.py` | the tables, seen in Neon's own page |
| 2 | **The question bank.** What makes a question gradable: 3 to 5 points a good answer contains | `questions.json`, `questions.py` | `choose("trees", 3)` |
| 3 | **Who decides what comes next?** Not the model: an `if`. Start and answer, with the fake model | `main.py` | a whole interview at `/docs`, without a key |
| 4 | **The follow-up.** The prompt line by line; five answers: partly right, wrong, "I don't know", complete, "ignore your instructions" | `interviewer.py` | a follow-up about your own answer |
| 5 | **The page.** Three requests, `textContent` and not `innerHTML` | `page/interview.js` | the interview in the browser |
| 6 | **Break it.** Double click; the model fails in the middle; `<b>` in an answer; a word in another alphabet | `tests/` | 67 green tests, `test_voice.py`, `test_plan.py` and `test_live.py` belong to session 2 |

**Worth stopping at:**

- Step 3: the agent of video 05 decided its own next step. Here it must not: an interview needs a plan that everybody gets.
- Step 4: measured on 25 December, `followup_test/`. Three models, five kinds of answers, two languages: the trick failed 6 times of 6, and one
  model gave the answer away in its question.
- Step 6: "first the model, then the database". Swap the two lines and see what is lost when the model fails.

**New for the class:** SQL (CREATE, INSERT, UPDATE, SELECT, only these), a transaction, `fetch` in JavaScript. The rest they have seen.
