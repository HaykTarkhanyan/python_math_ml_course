# ML interview prep platform: plan for review

**Status:** approved 25 December 2026 (DECISIONS #144, #145): one codebase, a project showcase built together in class; all four parts below; the
user picks Armenian or English. **Q142** FastAPI and one page. **Q143** Postgres from day one (Neon). **Q144** typed first, as in the
table. **Q145** clips from the lecture videos, fewer than 20, no corrections by hand. Open: the dates. **Built the same day:** session 1's
app (`app/`), the spoken demo (`voice_demo.py`), the speech test (`speech_test/`), the outline (`SESSION_1_OUTLINE.md`).

**27 December: opened for students** (DECISIONS #148). The app became something they can really prepare with: sign-in with Google and a class code
(Q154), $1 of AI a month for each (Q153), a plan for one job from a pasted description, with Metric AI Lab ready-made, several topics at once, 52
questions, a verdict for every point of a good answer (Q155), progress and history. It runs on Render's free plan (Q152):
https://metric-academy-interview.onrender.com, see `app/README.md`. What this changes for the sessions: 1 and 2 use the version from before (see their outlines); 3 no longer builds the grading but
**measures** it, with `check_test/` as the beginning; of 4, weak topics are done, the big question bank is still to come.

## What it does

You open a page, pick a topic and a language, and get a mock interview:

1. It asks a question out loud, for example "What is overfitting, and how would you notice it?"
2. You answer out loud. You see what it heard and can correct it.
3. It asks one follow-up about something **you** said or left out: "You said the test error goes up. Why not look at the training error alone?"
4. At the end you get a score per question, what was missing, and a link to the slide or notebook where we taught it.
5. Next time it asks more about the topics that went badly.

## The four parts, and what the class already knows

| Part | What we build | Comes from |
|---|---|---|
| The interviewer | the agent loop with a plan: question, answer, one follow-up, next | videos 05-06 |
| Voice | speech to text, the interviewer, text to speech, in the browser | video 12 (taught 27 December) |
| Scoring | a rubric per question: 3 to 5 points a good answer contains; a model checks each one | video 10 (evaluation) |
| Questions from our course | questions written by a model from our decks, checked by a person, each with its source | videos 08-11 |
| Progress | every answer saved; weak topics come back sooner | new: a small database |

## Sessions

Each session ends with something that runs.

| # | Session | At the end of the class |
|---|---|---|
| 1 | **An interview, typed.** 20 questions chosen by hand, the interviewer with follow-ups, every answer saved | a full interview on a page, by keyboard |
| 2 | **Out loud.** The browser's microphone, the transcript you can correct, the spoken question; then a live conversation, with the plan in our code | the same interview, spoken, and a live one |
| 3 | **Is the grade fair?** 30 answers graded by hand, then the model's grades next to them | a score we can defend, with a number for how often it agrees with people |
| 4 | **Questions from our own course, and weak topics.** The question bank grows from 20 to a few hundred, with sources | the platform picks your next question |

After that, videos 14 (cloud) and 15 (shipping) put it on an address that anybody can open.

Why typed first: scoring, saving and follow-ups all work on text. If voice breaks in class, the interview still runs.

## The choices, as they were offered

### Q142: the web framework

| Option | For | Against |
|---|---|---|
| **FastAPI and one HTML page** (my pick) | the shipping lesson's template already is this, with limits, a spending cap and 24 tests; the browser removes the echo, so no headphones; the same code goes online in video 15 | about 100 lines of JavaScript for the microphone, which students have not seen |
| Gradio | microphone and sound are ready-made, all in Python | the shipping lesson would need another example, or both; harder to shape into a real product |
| Streamlit | easy pages, a microphone widget exists | reruns the whole script on every click, awkward for a conversation; rejected once in #139 |

I would switch to Gradio if you want zero JavaScript in class. **Hard to change later:** yes, it is the frame of everything.

### Q143: where answers and progress are saved

| Option | For | Against |
|---|---|---|
| **SQLite, moving to Postgres when it goes online** (my pick) | a file, nothing to install, real SQL (asked for by 48% of Armenian ML employers) | one move later: free hosts like Render delete files at every restart |
| Postgres from the first day (Neon, free plan: 1 GB per project) | no move later | every student needs an account and a connection string in session 1 |

**Hard to change later:** no, if all SQL stays in one file.

### Q144: the order of the sessions

As in the table (typed, voice, scoring, course questions), or voice in session 1, right after the voice lesson.

### Q145: whose speech do we test on?

Recognition was measured only on people reading Armenian. An interview sounds different: Armenian with "overfitting" and "gradient descent"
inside. This has to be measured before class, because a wrong transcript gives a wrong score. It needs about 20 short clips with
the correct text.

- **Clips from your own lecture videos** (my pick): real speech, no recording. I cut 20 clips and draft the texts, you correct them.
- You record 20 short answers.
- Both.

## What can go wrong

- **The transcript is wrong, so the score is wrong.** That is why the user sees and corrects it before scoring.
- **The grader is generous.** Models often accept a fluent, empty answer. Session 3 includes such answers on purpose.
- **Money.** An interview of 8 questions with follow-ups costs about $0.12 from January, when Google doubles the price of our voice:
  about $0.07 voice, $0.04 speech to text, under $0.01 for the model. That assumes answers of 40 seconds and voice turns of 10. 30
  people doing 5 interviews each: about $18.
- **A live interview costs more:** about 1 cent a turn and rising, 13 cents for two questions in 4.3 minutes. It needs its own limits, in minutes
  and in dollars (#147).
- **Voices are personal data.** We save the text, not the recording.
- **The repository is public.** The code is public; what people answered is not.

## Prepared for session 1 (25 December)

1. The mixed-speech test: the hosted recognizers catch 7 to 9 of 9 English terms, the free one on the laptop 4 (`speech_test/README.md`).
2. A spoken interviewer in the terminal (`voice_demo.py`), and since 26 December the voice in the page itself (#146) and a live interview, a conversation with nothing to press (#147).
3. The app of session 1: 23 questions with their points, checked against the decks, the page, 67 tests (`app/`).
4. The outlines of session 1 (`SESSION_1_OUTLINE.md`) and session 2 (`SESSION_2_OUTLINE.md`).
