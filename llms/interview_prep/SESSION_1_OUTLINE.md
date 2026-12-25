# Project session 1: an interview, typed

**Goal:** at the end everybody has a full interview on a page, by keyboard, saved in their own database. The finished code is in `app/`; in
class it is built in this order, and after every step something runs.

**Before class, by everybody:** a Neon account and a project (free, no card), uv installed. This is the step that can eat the session.

| # | Step | File | What runs afterwards |
|---|---|---|---|
| 0 | What we build, in one demo. The spoken version for a minute, then the page | `voice_demo.py`, `app/` | - |
| 1 | **Two tables.** What is worth saving? An interview, and its turns. Why the id is a long random one | `database.py` | the tables, seen in Neon's own page |
| 2 | **The question bank.** What makes a question gradable: 3 to 5 points a good answer contains | `questions.json`, `questions.py` | `choose("trees", 3)` |
| 3 | **Who decides what comes next?** Not the model: an `if`. Start and answer, with the fake model | `main.py` | a whole interview at `/docs`, without a key |
| 4 | **The follow-up.** The prompt line by line; five answers: partly right, wrong, "I don't know", complete, "ignore your instructions" | `interviewer.py` | a follow-up about your own answer |
| 5 | **The page.** Three requests, `textContent` and not `innerHTML` | `index.html` | the interview in the browser |
| 6 | **Break it.** Double click; the model fails in the middle; `<b>` in an answer; a word in another alphabet | `tests/` | 22 green tests |

**Worth stopping at:**

- Step 3: the agent of video 05 decided its own next step. Here it must not: an interview needs a plan that everybody gets.
- Step 4: measured on 25 December, `followup_test/`. Three models, five kinds of answers, two languages: the trick failed 6 times of 6, and one
  model gave the answer away in its question.
- Step 6: "first the model, then the database". Swap the two lines and see what is lost when the model fails.

**New for the class:** SQL (CREATE, INSERT, UPDATE, SELECT, only these), a transaction, `fetch` in JavaScript. The rest they have seen.

**Homework:** two new questions with their points, for a topic you know well (they go into the shared bank after a review), and one full
interview answered honestly. With your permission, those answers are what we grade in session 3.

**Open:** the date; whether each student has their own copy of the code or all work in one repository.
