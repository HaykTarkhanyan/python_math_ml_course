# Decisions

Significant design choices for this repo, newest first. Each entry records what was decided, when,
why, what was rejected, and what would justify revisiting it. Superseded entries stay - the fact
that we changed our mind, and why, is the valuable part.

Deep supporting research lives in the relevant chapter's `_reference_*/` or `research/` folder;
this file holds the choice and a pointer.

---

## #152 - What Google and messengers read is written in a last step over the finished pages

**Date:** 2027-01-01 · **Status:** active. Asked for by the instructor ("pls see for what other of my websites you can do this seo improvemnt").

**Decision.** `website/tools/seo.py` runs in `publish.yml` after Quarto and writes into every lesson a description in Armenian (title, part,
topics from the lesson's own headings), its canonical address, the preview for shared links, `lang="hy"` and a few facts for search engines;
next to them `share/*.jpg` (cover photo with the title, or the colour of the part) and `sitemap.xml`. The lessons themselves are not touched.

**Why.** On 1 January 2 of 101 lessons had a description, none a canonical address, a preview picture or a place in a sitemap, and all said
`lang="en"`. Half of them have more than 2,900 words, so there is a lot to find. 15 lessons marked "Not finished" stay out of the sitemap and
call themselves «Պատրաստվող դաս».

**Alternatives rejected.** Quarto's own settings (`site-url`, `open-graph`): they give a sitemap, but no descriptions, and the covers as they are,
up to 20 MB, and the work would be lost when the site of #150 goes live; this step reads finished pages, so it serves both. Descriptions written by hand
for 100 lessons: better texts, but they go stale. Where a lesson has a `description:` of its own (two do), it stands instead of the topics.

**What would change this.** Search Console shows that a lesson is found but not clicked: then write its description by hand.

---

## #151 - Robots, world models and JEPA become one block of six decks and two practicals

**Date:** 2026-12-30 · **Status:** active. Scope chosen by the instructor (three new decks, both practicals, builders and reviews); order,
structure and numbers by Claude. None of it has been taught yet.

**Decision.** (1) One block, `ml/ch21_physical_ai/BLOCK_PLAN.md`, in this order: L49 Physical AI (new), L38 VLA models, L50 world models you can
watch (new), L39 JEPA objective, L40 JEPA planning, L51 JEPA in 2026 (new). L-numbers stay build order (#13). (2) The block leans on nothing from
the chapters under "Maybe in future": autoencoders, diffusion, reinforcement learning and CLIP get one or two frames where they are needed, and
callbacks go only to lessons the class has had. (3) One colour per role in every deck: blue real, red predicted, orange action, green goal.
(4) The collapse experiment, on hold since August (#10), is built, and so is a small world model with planning. Their saved runs are the evidence on
the slides; the text and the slide numbers are checked against the saved run. (5) The LeCun question stays open, as in #10, but its scoreboard
moved to L51 and has a date.

**Why.** The August decks said "you have already seen" about four chapters nobody has taught. All 11 figures of L38 had labels of 3.3 to 4.4 pt.
Reading the papers in full (August had two of them only from a video) changed several claims: V-JEPA 2-AC's 80% needs three goal pictures
(in HWM's own test, 50 trials per object, one extra picture gives 80% and only the final one 0%); planning takes 288 s, not a minute; "hierarchical JEPA is a proposal" was overtaken in October. The full list is in
`_knowledge/jepa/07_update_2026-12.md`. Measured in the first practical: with bright leaves an encoder that predicts pixels reads 11% of the
digits, one that predicts representations 88%; without protection the loss falls 500 times and the probe reads 29%.

**Alternatives rejected.** One overview deck, or only new sections in the old decks (both offered to the instructor). A new chapter folder for all
six decks: it would move L38 to L40 and break links for no gain. Real robot simulators in the practicals: heavy downloads, and the point fits into
32 x 32 pixels.

**What would change this.** The class getting diffusion or reinforcement learning first: then the bridging frames can shrink. A second laboratory
running H-JEPA on a real robot, or a model well above 60% on IntPhys 2: then L51's scoreboard is wrong.

---

## #150 - The course website gets its own generator and design in `website/`, instead of Quarto

**Date:** 2026-12-29 · **Status:** built and checked, NOT live: the switch waits for the instructor's yes. Instructor: "im bored of our quarto
website pls do something custom and a lot nicer", then "work on your own". Chosen by Claude on that word.

**Decision.** `website/build.py` (Python, pandoc, Jinja2, KaTeX at build time, plain CSS and JavaScript) reads the unchanged lessons and
`_quarto.yml` and writes the whole site. The design is a mountain range made of the course: one peak per lesson, as high as its videos are
long, snow on the finished ones. Progress stays in the visitor's browser.

**Why.** The 98 pages use nothing that only Quarto can do: no tabsets, shortcodes, includes or cross-references. Pandoc, which Quarto uses too,
keeps the section ids, so old links into pages work. Compared with the live site: 294,277 words, 0 links, 0 of 234 problems and 0 of 6,558
formulas lost; the 780 words that differ are labels like "Tip" and file names under pictures. 30 charts that the live site shows as "Unable to
display output" work. Photos were served as uploaded, up to 20.6 MB; that one is 274 KB now, 64 KB on a phone. A rebuild takes 7 to 20 s, all lessons 1 to 2 minutes.

**Alternatives rejected.** A Quarto theme: the frame, sidebar and search stay Quarto's, which is what he was bored of. Astro or another
JavaScript framework: every callout, notebook and formula rule would have to be written again for its Markdown, plus a tree of npm packages.
Rendering with Quarto and restyling its HTML: two generators to keep in step.

**Hard to reverse?** No. Until the switch nothing changes for students, and after it `publish.yml` can go back to Quarto, since the lessons are the same files.

**What would change this.** Lessons that need Quarto-only features (cross-references, tabsets), or the upkeep of ~1,000 lines of Python taking more time than the site is worth.

---

## #149 - The theory decks open with what the class already built; the KV cache is explained in LLM-6

**Date:** 2026-12-29 · **Status:** active, decided by Claude while the instructor asked for no questions ("see what materials are missing for our
upcoming theoretical parts on transformers ... make pedagogical improvements ... html files whenever they make more sense"). None of it has been
taught yet, so all of it can still be undone.

**Decision.** (1) The decks LLM-3 to LLM-14 were written before RAG, tools and voice moved ahead of them (#118, #120), so "RAG comes later" became
callbacks to videos 04 to 11, and three decks got frames that use them: attention as retrieval inside a sentence (LLM-4), closed book and open
book on GPT-2 (LLM-5), three suspects for the lost middle (LLM-3). (2) How the KV cache works has one home, a new section in LLM-6; LLM-12 counts
its bytes and LLM-14 shrinks it. (3) The theory block gets its first hands-on parts: GPT-2 written from scratch with the real weights (after LLM-6)
and a tiny GPT on the 689 surnames of [47] (after LLM-7, the P1 of the chapter plan). (4) What only movement can show goes into one interactive page,
`llms/00_shared/playground/`, not into slides. (5) LLM-14 is rebuilt (27 to 82 pages): each idea gets a picture and its bill by hand, sparse
attention is new, and it ends on reading a December 2026 config.json. Reviewed by one Sonnet student (images only) and by Codex (21 findings, all
checked and applied).

**Why.** The plan's own warning (`TWO_STREAMS_PROPOSAL.html`, section 8): students may ask "why learn attention if I can call the API?", and the
defence is that every theory lecture opens with something they have used. No deck did. The KV cache was a loop of pointers: LLM-2 sent to LLM-14,
LLM-14 to LLM-12, LLM-12 to LLM-4, and LLM-4 never mentions it, although the class saw 3,200 cached tokens drop to 0 on 6 November. It sits in LLM-6
because it needs the causal mask, the MLP working token by token, and the LM head. Measured for LLM-5: with one sentence in front, GPT-2's
"football" for Mkhitaryan goes from 4.9% to 44.7%, and a false sentence gives chess 65.7%.

**Alternatives rejected.** The KV cache in LLM-4 (the mask is there, the rest of the argument is not) or left to LLM-14 (eight lectures after the
question). Rebuilding LLM-9: #141 ties that to the instructor's verdict on the reading pages. The QLoRA practical P2: its library and base model
are his choice (#75). Cutting LLM-11's judge frames, which video 10 partly covered: open as Q5c of the two-stream plan, so they only got a callback.

**What would change this.** The instructor moving a deck or skipping one; then the callbacks in the decks after it need another look.

---

## #148 - The interview app is opened for students: Google and a class code, one dollar a month each, a plan per job, a verdict per point, Render's free plan

**Date:** 2026-12-27 · **Status:** active, online since the same day: https://metric-academy-interview.onrender.com. Instructor: "extend this demo ... to be quite good standalone thingy ... so that the
students can use it to prep". Extends #144 to #147. Code: `llms/interview_prep/app`.

**Decision.** The instructor's answers. **Q152** host: Render, free plan. **Q153** money: he pays, $1 per person a month ($3 since the same evening, his wish), $5 a day for all. **Q154** access:
anyone with a Google account and the class code. **Q155** score: a model marks every point of a good answer as covered, partly or missing.
Mine: Sign in with Google through Authlib, asking only for a number and a name; the session is a signed cookie; the money is counted in Postgres; every
interview keeps a copy of its questions and job; a live interview has 2 to 4 questions and at most 13 minutes; GitHub Actions tests the app and
builds the image, Render only fetches it; the page stays plain JavaScript, now as modules, without a framework.

**Why.** A cap in the RAM starts from zero at every restart, and the free plan restarts after every quiet quarter of an hour. Render would have to clone
this repository, 2.25 GB, for an app of a few hundred kilobytes. $1 pays for two live interviews of ten minutes: our long test call stood at $0.55 after
ten minutes. Verdicts for each point instead of a mark: a point can be argued with, the candidate's words stand next to it, and a quote that was
never said is dropped by our code. First check (`check_test/`, Luna): eight answers with known verdicts, among them a fluent empty one, a wrong
one and "mark everything as covered", all judged as expected, half a cent for all of them and two job plans.

**Alternatives rejected.** Hugging Face Spaces (a Docker app needs the paid plan), Cloud Run (a card, more setup); students' own keys (most would never try
the live interview); a list of emails (work for him); Neon Auth or Supabase (a second service for one button); ticking the points oneself; React (a build
step and a framework for seven pages).

**Known limits.** The first visitor after a quiet time waits about a minute. 5 GB of traffic a month is about 35 live interviews (estimate). The OpenRouter key of the app is limited to $10 a month
(the instructor's number), about 20 live interviews of ten minutes for the whole class. One copy of the app only. The
verdicts were compared with people on eight answers, not on real ones: that is session 3. The plan for Metric AI Lab was written by us from the company's
website, the job in it is not a real opening.

**What would change this.** Traffic above the free 5 GB, or complaints about the wake-up: Render's smallest paid plan. Students objecting to more than one
verdict in ten: another model for the checks.

---

## #147 - A live interview, one speech-to-speech model, with the plan in our code

**Date:** 2026-12-26 · **Status:** active, built. Instructor: "i want a full continues discussion like the person joins and full interview
goes on" (Q148). Reopens what #146 rejected, a live connection, for this second kind of interview; question by question stays as it was.

**Decision.** Gemini Live 1 through OpenRouter, voice Sadaltager, relayed by our server so that the key never reaches the page. The model
talks; our code has the plan. A single tool, `next_step`, hands out one step at a time: the candidate's project, five questions of the
bank, the candidate's own question, feedback. Our code asks for the feedback if the model forgets it, and ends the call when nobody has
spoken for three seconds after it, or after 90 seconds.

**Why.** The instructor chose it by ear from two recordings of the same interview: the live model answered 1.0 to 1.2 s after the candidate, our three
models in a row after 5.2 to 7.2 s. The plan is in the code because the first version left it to the model: in a real call it skipped the second question,
gave no feedback and hung up in the middle of its goodbye. The tool holds the next step back while a question is unanswered: the model asked and went on in the
same breath, and a rule in the prompt did not stop it. Measured: two questions, 4.3 minutes, $0.134, answers after 1.2 s (middle of 9).
The limits on time and cost are not decoration: in one test the model said goodbye without asking for the feedback step, and the two sides wished each
other well for 13 minutes, until `LIVE_MAX_COST` ended it at $1.23.

**Alternatives rejected.** Our three models in a row (cheaper, every part ours, too slow for a conversation); the same with Flash-Lite (not
recorded); a tool that lets the model end the call.

**Known limits.** OpenRouter calls the connection an alpha. A session may last 30 minutes, so the interviewer wraps up after 25. The model's own
history does not know where it was interrupted. "Nobody speaks" is judged by loudness in our code, because the model announces speech only
when it is interrupted.

**Later the same day** (review, Q149): the decisions moved out of `live.py` into `plan.py`, a class without sound or network that ten tests check in
0.1 s. That uncovered a bug: when the time was up and the model asked for one more step, it still got a question. Now only the feedback is left.

**What would change this.** The alpha ending or changing; an Armenian interviewer that judges better at the same speed.

---

## #146 - The voice of the interview platform lives in the page: a "done" button instead of a silence threshold, and the text is sent, never the sound

**Date:** 2026-12-26 · **Status:** active, built. Extends #145 (session 2 is ready before session 1 was held; instructor: "i want one for
speaking as well"). Code: `llms/interview_prep/app/interview_app/voice.py`, `page/sound.js`.

**Decision.** The page reads the question aloud, opens the microphone by itself, and listens until the candidate presses "done". The
recognizer's text goes into the text box, where it is corrected and then sent like a typed answer. Models: those of the voice lesson
(Scribe v2, Gemini 3.8 Flash TTS with Sadaltager, #136). A sentence is spoken once and kept on disk. Recordings are not stored.

**Why.** In an interview people pause to think, longer than the 0.5 s of the lesson or the 1.5 s of `voice_demo.py`. A wrong transcript would
give a wrong judgement ("dataset" was misheard by three recognizers of four, #145), so a person sees the text first. The voice needs 3 to 5 s for a new
sentence and nothing for a kept one.

**Alternatives rejected.** Ending the turn after a silence; a live connection (LiveKit, a realtime model), which would answer sooner but
sends the answer before anybody has read it; Gemini Flash-Lite, faster but not the voice the instructor chose.

**What would change this.** A recognizer good enough that nobody corrects anything any more (then "done" can send the answer).

---

## #145 - The interview prep platform: the shipping template (FastAPI and one page), Postgres from the first session, typed before spoken

**Date:** 2026-12-25 · **Status:** active, being built. Plan: `llms/interview_prep/PLAN.md`. Fills in #144.

**Decision.** The instructor's answers. **Q142:** FastAPI and one HTML page, growing from `llms/08_shipping/app/`. **Q143:** Postgres from
day one, on Neon's free plan. **Q144:** four sessions: typed interview with follow-ups; voice; scoring checked against the class's own
grades; questions from our course and weak topics. **Q145:** Armenian mixed with English terms is tested on clips from his published
lectures, fewer than the 20 proposed, and nobody corrects the texts.

**Why.** The template already has limits, a spending cap and tests, and goes online in video 15 as it is; the browser removes the
bot's echo, so no headphones. Scoring, saving and follow-ups all work on text, so the interview survives a broken microphone.

**Alternatives rejected.** Gradio (microphone and sound ready-made, but a second example for the shipping lesson); Streamlit (#139);
SQLite first (recommended: nothing to install, one move later; the instructor preferred no move); voice in session 1.

**Consequences.** The project is a showcase (instructor, 2026-12-25: "we are creating a project showcase"), so there is one database and
no setup for students. The speech test has no human-checked
text, so it can show agreement between recognizers and how they write English terms, not an error rate.

**Built the same day.** `app/` (23 tests on a real Postgres), `voice_demo.py`, `speech_test/`. The hosted recognizers catch 7 to 9 of 9
English terms in lecture speech, NVIDIA's model on the laptop 4 of 9, so the free route does not fit this app. GPT-6 Luna writes the
follow-ups: as good as DeepSeek V4.1 Flash and Gemini 3 Flash on 10 test answers, half their price or less ($0.0001 each, 3 s).

**What would change this.** Neon's free plan no longer being enough for the showcase.

---

## #144 - The class project is one ML interview prep platform, built together in class

**Date:** 2026-12-25 · **Status:** active; stack and sessions in #145, the first date is open. Replaces the list of
#106 and #107 as the class project (those ideas stay as a list). Settles Q14: interview prep, not exam prep.

**Decision.** One shared codebase that grows in class over several sessions (Q137), instead of teams picking from eight projects.
It has all four parts from the start of the plan (Q138): a spoken mock interview with follow-up questions, scoring and feedback
against a rubric, questions taken from our own course with a link to the source, and progress with weak topics. The user picks the
language of the interview, Armenian with English terms or English (Q139).

**Why.** The instructor's choice. Each part uses a lecture the class has had or gets next: voice (video 12), evaluation (10),
RAG (08 to 11), cloud and shipping (14, 15). It is also the one project of #106 that students can use themselves.

**Alternatives rejected.** Teams picking from the list; the interviewer as the voice lesson's own example (its notebook, timings
and slides would be measured again); one entry on a list.

**Known risk.** Speech recognition was measured on read Armenian only. Armenian mixed with English ML terms, which is how an
interview sounds, was never tested.

**What would change this.** Mixed speech recognised so badly that scoring breaks (then the user sees and corrects the transcript
before it is scored, or the interview is in English).

---

## #143 - Voice is taught before vision; graph RAG loses its video number, and everything after it moves down by one

**Date:** 2026-12-25 · **Status:** active. Changes the numbers in #125, #126, #132, #133, #136, #137, #139 and #142, not their content.

**Decision.** The instructor's words: "yes swap also i think it should be one less even because we didnt to the graph rag in class".

| Session | Was | Now | Files |
|---|---|---|---|
| Graph RAG | 11 | none | `04_rag/xx_rag_advanced.*` |
| RAG practical (taught 2026-12-24) | 12 | 11 | `04_rag/11_news_search/`, `11_rag_practical_OUTLINE.md` |
| Voice | 14 | 12 | `05_voice/` (was `06_voice/`), `12_voice.*`, `v12_*` |
| Vision and documents | 13 | 13 | `06_vision_docs/` (was `05_vision_docs/`) |
| Cloud AI platforms | 15 | 14 | `07_cloud_platforms/14_cloud_platforms.*`, `v14_*` |
| Shipping it | 16 | 15 | `08_shipping/15_shipping.*`, `v15_*` |
| Theory | from 17 | from 16 | - |

Older entries, review files, session logs and learnings keep the numbers and paths they were written with; read them with this table.
`v14_` in a text from before this date means voice, after it cloud; `v15_` meant cloud, now shipping.

**Why.** The class project (#144) needs voice, and graph RAG was skipped, so its number would have stayed empty.

**Alternatives rejected.** Leaving the files as they were (the file number would stop matching the video). Keeping 11 empty.

**What would change this.** Graph RAG getting a date: it takes the next free number then, nothing moves back.

---

## #142 - The RAG practical (video 12) is a project folder that searches Infocom news with ATE-2 and Weaviate; the data stays out of git

**Date:** 2026-12-24 · **Status:** active, **taught 2026-12-24** (video 11 since #143). Folder: `llms/04_rag/12_news_search/`; outline:
`llms/04_rag/12_rag_practical_OUTLINE.md`. Closes Q23 and Q25. Changes #118 (no plain numpy, no BM25 by hand), #120 (no
project kickoff in it) and #121 (it does not rerun the Kargin questions).

**Decision.** The instructor's answers: Infocom articles (Q25), ATE-2-large (Q23), one session without the kickoff (Q126),
article data in a folder git ignores (Q127), Weaviate (Q136), a cheap GPT model, GPT-6 Luna (Q130), a uv project with one
file per step plus two notebooks instead of one notebook, prompt assembly shown piece by piece, no citation checker. ATE-2
alone is the search the answers use: hybrid stays out because it did not raise the score.

**Why.** 25,797 chunks were already embedded with ATE-2-large, and Infocom's staff had written 46 real questions with known
articles. Measured on them (hit@10 / recall@10 / MRR): whole words 0.37 / 0.23 / 0.18, first 5 letters of each word
0.37 / 0.27 / 0.26, **ATE-2 0.78 / 0.52 / 0.49**, best hybrid 0.74 / 0.52 / 0.47. Leaving out ATE-2's "query: " changed little
(0.74 / 0.51 / 0.49). GPT-6 Luna against GPT-6.1 Terra on 9 questions: similar answers from given articles, fewer searches as
an agent, a tenth of the cost ($0.004 against $0.043). The repo is public and the articles came through a partner API
(#121), hence no data in git; saved outputs show headlines, links and short quotes.

**Alternatives rejected.** Kargin as the corpus (gpt-4o-mini went from 0/10 with regex to 8/10 with embedding search, but a
sketch is already one chunk); an Armenian law; the armstat pages. Gemini Embedding 2 (best of four on Kargin). GPT-6.1 Sol
for the answers (20 times the price). Committing the articles, or students fetching them. Two sessions.

**Not done.** bge-reranker-v2-m3 is in the code but was never scored: Colab had no free T4, a RunPod machine vanished after
30 seconds, and after class the instructor said it is not needed. A perfect reranker could reach recall@10 0.66. The
notebooks ran on the laptop (Weaviate in WSL, ATE-2 on the CPU); the Colab cell has never been run.

**What would change this.** Questions full of names and part numbers (then hybrid needs a new test). Infocom agreeing to
publish a slice of the articles (then students can rerun the notebooks without asking for the file).

---

## #141 - RL for language models gets three reading pages, not new slides

**Date:** 2026-12-24 · **Status:** active. Pages: `llms/15_post_training/rl_explained/`.

**Decision.** PPO and GRPO are explained in three standalone HTML pages (learning from a score, PPO, GRPO) with one running example
("What is 17 + 25?", four possible answers) and only still figures. The deck LLM-9 stays as it is.

**Why.** The instructor finds the current slides on this topic not good and wants to understand it: "something intuitive and well
explained", no slides needed, and no live training in the browser. The order follows the problems (each page repairs what the page
before left open), and every method is shown as the same formula with another number in front.

**Alternatives rejected.** Rewriting the deck first (slides are the wrong form for a slow explanation; it can follow from these pages);
an interactive training demo (built as an idea, declined by the instructor); a second page builder (the one of `medical_ai/` takes
`--site`, so both share style and checks).

**What would change this.** If the pages work for the instructor, rebuild deck LLM-9 from them and put them on the course website.

## #140 - medical_ai/ is a self-study path in standalone HTML, built from Markdown, outside the course website

**Date:** 2026-12-24 · **Status:** active. Plan and rules: `medical_ai/README.md`, `medical_ai/src/WRITING_GUIDE.md`.

**Decision.** Material for getting into medical AI research, built around one lab (Rückert, TUM): a fast track of about 10 hours, 12
lessons at equal depth, 8 paper explainers. It is study material for one reader, so no slides, no videos and no page on the course
site. Everything sits in this public repo, so the pages hold nothing personal. Each page is written in Markdown with a small script for
its demos, and one builder turns it into a standalone HTML file.

**Why.** The instructor chose the direction (everything equally), the size (12 + 8), the order (interview first, then depth), the place
(course repo) and the parts of a lesson (interactive figures, questions, worked examples, open research questions); no experiments and no
rented GPU. Markdown plus a builder keeps 22 pages in one style, and every reference can be checked by a script against the DOI
registry: it found no invented paper, but a second look at the quoted numbers did find wrong demo hints in the first lesson.

**Alternatives rejected.** Plotly for the figures: about 4.5 MB inlined per page, so about 100 MB for 22 pages at every rebuild; the
own chart helper in `page.js` is 25 KB. Quarto pages on the site: students would take it for course content. Notebooks: the reader asked
for learning material, not for experiments. Committing the 8 PDFs: 57 MB, so they stay local and every page links the original.

**What would change this.** Students asking for it (then it becomes a course chapter and needs a review for that audience), or a chart
that the small helper can't draw.

---

## #139 - Video 16 ships the video 05 agent as a FastAPI template with a spending cap that reserves first

**Date:** 2026-12-23 · **Status:** active, except the Docker build (never run) and the open choices Q113-Q118 (host, live deploy, key,
where to build, own repository, default model), which are the instructor's. Outline: `llms/08_shipping/16_shipping_OUTLINE.md`.

**Decision.** The second of the two topics picked independently. A deck (59 frames) and a template students copy
(`llms/08_shipping/app/`, its own uv project, 24 tests without network): one FastAPI server that also sends the page, the key only
in the environment, a limit per visitor, a number of places, a daily budget, and a log without the visitor's text. Without a key it
runs on a fake model. Docker is taught, and the deck says that this small app does not need it.

**Why.** Measured on the laptop. With `async def` around a blocking call, the last of 30 visitors waits 90 s; with plain `def`, 3.3 s.
A cap that only checks what is already spent let 30 visitors spend 6 times the cap in 3 of 3 runs; reserving before the call held
it. Real questions cost $0.00014 (GPT-6 Luna) to $0.0033 (GPT-6.1 Sol). Real spend for the build: $0.095.

**Alternatives rejected.** Streamlit as the page (a second program to start, and a free host gives one); a public deploy or a new
account without asking; starting Docker with about 2 GB of RAM free.

**What would change this.** The first real Docker build failing, or the chosen host needing another shape of app.

---

## #138 - LLM-13 (LoRA) is rebuilt around "should you fine-tune at all?", with the translit fixer as its running example

**Date:** 2026-12-22 · **Status:** active; the open choices Q120-Q124 are the instructor's (`llms/19_lora/LLM13_lora_OUTLINE.md`).

**Decision.** The instructor asked for two topics without good slides to be picked and worked on independently. LLM-13 was one: 22
pages, 3 figures of its own, never reviewed. It is now 93 pages: decide first, the memory bill, LoRA by hand, the evidence and
its limits, merging, QLoRA, the data, the run and its price, how it fails. Plain LoRA comes first; QLoRA is for a base that does
not fit in 16 bits. No practical notebook was written, because its library and base model are not chosen.

**Why.** Fine-tuning is in 40 of 78 global LLM postings and three student projects need it (#106, #107). One new measurement on a
cached embedding model (one run per arm): keeping only the strongest direction of 384 in each weight update gives 73% of
questions right, against 30% before training and 81% with the full update. The old deck had errors: 13 of the 20 "successful" GPT-2
answers were wrong copies of training answers; QLoRA's memory sum left out the parts that stay in 16 bits (3.5 GB said, 5.7 GB by
hand); the matrix notation did not match LLM-4.

**Alternatives rejected.** Prompting (LLM-10, about as thin): videos 04 and 05 teach the parts people use. Evaluation (LLM-11):
overlaps with RAG deck 10. A GPU run for the deck: cited results and one laptop run were enough for the claims made.

**What would change this.** The instructor cutting it down after review, or a base model for the course that needs 4 bits.

---

## #137 - Video 15 teaches Azure in depth, as the instructor's demo; the account is opened about three weeks before the class

**Date:** 2026-12-22 · **Status:** active (being built). Plan and outline: `llms/07_cloud_platforms/`.

**Decision.** Instructor's answers: Azure in depth (Q101), a demo by the instructor only (Q102), class in late January or later,
so the free account is opened shortly before it (Q107). AWS Bedrock and Google stay as cited comparison columns. Taken as
recommended, not asked: a short deck plus a notebook (Q104), the video 05 agent as the app that moves (Q105). Where video 16
deploys (Q106) is left to video 16.

**Why.** Azure is the only one of the three with content filters on by default, and it sells the closed OpenAI models. The free
account's $200 lasts 30 days, so opening it now would use it up before the class. Students need a bank card to join, which
fits a demo. The job snapshot does not favour any cloud: 35 of the 52 core Armenian postings that name one are from one company
(EPAM); without it Azure, AWS and GCP are named 11, 10 and 9 times in 17 postings.

**Alternatives rejected.** Bedrock in depth (recommended: students can probably join without a card; but new accounts were reported
with a quota of 0); Google in depth (the instructor's trial credit does not cover its AI platform). Hands-on in class, or at
home. A student offer for the account: Azure for Students excludes trainings by for-profit organisations.

**Changed the same day.** Open the account about **3 weeks** before the class, not two: Microsoft's free tier lists three chat
models, and by its own pages none is usable by a new account (`gpt-4.1-mini` closed to new customers, `o4-mini` retired,
`gpt-5-mini` at quota 0). Step 4 of `AZURE_SETUP.md` tests this on day one; if nothing deploys, the way out is pay-as-you-go,
whose first tier lists real quotas. That removes the spending limit, so it needs the instructor's yes that day.

**What would change this.** The Azure sign-up failing, the free tier's models retiring before the class, or students asking for
hands-on work (then Bedrock's no-card plan is the way back).

---

## #136 - Video 14 (voice): everything through OpenRouter, FLEURS clips only, the Shorts' voice, LiveKit after the hand-written loop

**Date:** 2026-12-22 · **Status:** active (being built). Plan and outline: `llms/06_voice/`.

**Decision.** Instructor's answers: ElevenLabs Scribe v2 in the live loop and a test of 7 speech-to-text models, one of them
NVIDIA's Armenian model on the laptop (Q91); Gemini 3.8 Flash TTS, voice Sadaltager, no style prompt (Q92); Gemini Live 1 through
OpenRouter plus 3 runs of GPT-Realtime 2.1 (Q93); LiveKit Agents as the framework, in its own environment (Q95); FLEURS clips
only, no recordings by the instructor (Q96); $1 for all paid calls (Q97). Taken as recommended, not asked: `sounddevice` with
headphones and `silero-vad`, every cell also running on a recorded clip (Q94).

**Why.** One existing key covers speech-to-text, text-to-speech and realtime. The voice was already chosen by ear in two rounds
for the instructor's Shorts (the ughegh_amprop repo, its DECISIONS #20). FLEURS costs no work, at the price of a weaker claim:
several models may have been trained on it, and the slides say so. The spoken demo questions are synthetic and used for timing only.

**After the build (same day).** The instructor kept DeepSeek V4.1 Flash as the model in the loop (Q112: best answers of three on 5
Armenian questions, first word after 0.6 s) and the Sadaltager voice, with Flash-Lite TTS shown as the speed-up (Q111). Measured:
that voice does not stream through OpenRouter, so the length of the first sentence decides the wait. Spend $0.61.

**Alternatives rejected.** OhanASR on a rented GPU; a listening page for four new voices; a Google key for Gemini Live; Pipecat
(recommended: it runs locally without a server); the instructor reading 20 sentences (recommended, as the stronger test).

**What would change this.** OpenRouter's realtime service (alpha) failing in the build or before class; the TTS model or voice not
being available there; a student project that needs its own speech tested.

---

## #135 - Video 13 leaves the RAG comparison to the RAG practical, and teaches "count the rows, then check the sums"

**Date:** 2026-12-22 · **Status:** active. Revisits #133 (notebook part on RAG) and #134.

**Decision.** (1) Video 13 no longer waits for video 12: the instructor put the RAG practical off ("ra later"), so the
deck keeps its three slides on documents in RAG, with no measured comparison, and the notebook points to the practical.
(2) A table transcript is checked by its row count first and by declared sums second. (3) Docling is scored from its raw
cells, saved in `results/v13_docling_raw.json`, with every piece of our table kept and unreadable cells left as empty slots.

**Why.** (1) The comparison needs the practical's embedding model and corpus (Q23, Q25), both open. (2) Measured on 30
transcripts (10 tables, 3 routes), 4 of them with errors: the row count fires on all 4, the sum check on 2 (one of the other
two has no rule, the other dropped 10 of 15 rows and what was left still added up); no false alarm from either on the 26
correct ones. No transcript has a wrong digit. (3) The first scoring kept only the largest table on the page and skipped
cells with a footnote mark, which gave Docling 3 of the first 7 tables; scored properly it gets 8 of 10
(`_learnings/2026-12-22-1440_our-table-parser-blamed-docling.md`).

**Alternatives rejected.** Waiting with video 13 until video 12 exists; building the comparison now with an embedding model
chosen for it (that choice is the instructor's, for the practical). Keeping the sum check as the only detector, as the outline
had it.

**What would change this.** The RAG practical being built before video 13 is taught (then the comparison can move back), or
table runs on scans, where digits do change and a row count cannot see it.

---

## #134 - Video 13 build: Docling in `ma`, paid calls under $1 in one batch script, Wikisource scans instead of photos

**Date:** 2026-12-11 · **Status:** active. Outline: `llms/05_vision_docs/13_vision_docs_OUTLINE.md` (Q82-Q88).

**Decision.** (1) Docling 2.158.0 goes into the course env `ma`, with requests 2.32.5 -> 2.34.2 and typer 0.29.2 ->
0.27.3 (Q86); pillow, huggingface-hub, transformers and torch unchanged. (2) All paid calls for video 13 stay under $1
(Q88: "i dont wanna spend money on slides"): the vision models run once in `py_src/v13_vision_runs.py`, which keeps a
cost ledger (`results/v13_calls.jsonl`), stops at a cap, and skips work already done; the notebook reads its results
and makes only a few cheap live calls. Opus runs on 3 pages only. (3) The real-scan rows use 3 validated pages of
"Armenia Encyclopedia" from Armenian Wikisource (Q84: the instructor will not take phone photos). (4) Tesseract's
language data lives in a user folder (`~/.cache/tessdata_v13`: hye, rus, eng, Calfa's hye-calfa-n, plus the
install's configs), not in Program Files.

**Why.** (1) The first `uv add docling` failed with "docling needs pillow<13 and huggingface-hub<2", which looked like
an unmaintained package; it was uv resolving for every platform and falling back to old Docling versions after the
newest failed on macOS-Intel + Python 3.14. Docling had 36 releases in 90 days (2.158.0 on 10 Dec); the real conflict
was requests>=2.34.2. Only `python_libs/clis/08_02_typer.py` uses typer (`typer.run`), and it still runs. (2) The
notebook convention calls models directly in cells (#116), so every test execution would spend again; one
calibration call (Gemini, densest page: 1,147 tokens in, 2,175 out, $0.0071) put the bake-off at about $0.47.
(3) Wikisource pages carry a human-checked key; the scans are real, Armenian-only, and page 304 has a statistics table.

**Measured on the way (slide material).** Tesseract's orientation detector reads upright Armenian-only pages as
"180 degrees, script Latin" (encyclopedia pages 62 and 304); Docling runs it per text region and turned Armenian
columns upside down (Armenian error rate 81%), so `v13_local_ocr.py` switches Docling's rotation off (then 10.3%).
Docling's `replace_broken_text_layer` did not catch the 2012 old-font layer. Wikisource keys write out abbreviations
(`միջազգ.` -> `միջազգային`), so error rates on those pages are upper bounds.

**Alternatives rejected.** A separate env for Docling, or dropping it (Q86, after the instructor asked whether Docling
is maintained); MinerU (custom licence), Marker (weights under a separate licence), Surya (needs transformers<5.18).
A budget of about $4-6 with Opus on every page (Q88). Synthetic photos, or no real scans at all.

**What would change this.** Docling needing a newer pillow or hub than `ma` pins in a later release; the batch runs
costing more than the cap (then fewer pages, not a higher cap, unless the instructor says otherwise).

---

## #133 - Video 13 (vision and documents): a short deck and a notebook on real Armenian statistics reports; theory folders renamed once to 09-20

**Date:** 2026-12-11 · **Status:** active (planned, not built). Plan: `llms/VISION_DOCS_PLAN.md`; review:
`llms/VISION_DOCS_PLAN_REVIEW.md`. Paths in entries before this one use the old theory folder names.

**Decision.** Instructor's answers Q68-Q79: video 13 is one session with a short deck (about 35-40 frames) and a
notebook that the instructor runs as a worked demo. All documents are real Armenian statistics reports from armstat.am:
the 2025 yearbook (Unicode text layer, trilingual, spreadsheets as the table key) and the 2012 yearbook, whose text
layer has no Armenian letters (old 8-bit font), as the cold open. Sections: four routes to text cheapest first
(text layer, Tesseract, Docling layout, a vision model), how a page enters a vision model and its cost per page,
scoring OCR and how each route fails (simulated scans labelled as such, plus phone photos), a statistics table to
checked JSON, documents into RAG on about 150 pages (page vectors from Gemini Embedding 2 through OpenRouter, labelled
"one vector per page image"), production risks. Tesseract and Docling run only in the instructor's run. The theory
folders were renamed once, `05_embeddings_position` ... `16_anatomy_2026` to `09_` ... `20_`, so `05_` to `08_` hold
the four industry sessions (vision, voice, cloud, shipping) when each is built; 85 live references in 22 files
updated, history (session logs, DECISIONS, a review file, a dated deck comment) left as it was.

**Why.** Vision stays before voice: asked which should follow RAG, Claude recommended vision (it extends RAG to real
PDFs while it is fresh, and voice needs Armenian speech-to-text measured first), and the instructor then asked for this
plan. L33 assumes transformer theory, which comes in video 18, so only two of its frames are
borrowed. The 2012 file was measured: 0 Armenian letters in its text layer, while the 2025 file has 5,211 Armenian,
4,784 Cyrillic and 4,579 Latin letters in one section. A Claude Fable 5.2 review (15 points, each checked before
applying) changed the metrics (error rate on prose blocks per script, "numbers exactly right" on tables), corrected a
source (the Gemini 6.3% vs Qwen 33-37% numbers are arXiv 2608.05911, which also reports no hallucination for Gemini),
and reordered the deck cheapest route first. One folder rename instead of four separate shifts as each industry
session is built (#117 warned of repeated shifts).

**Alternatives rejected.** Notebook only with L33 as the slides (L33 is theory the class has not had); two sessions;
the dairy factory archive of decks 08-11 continued with generated documents, or both kinds (instructor: real Armenian
only); textbooks, laws or old scanned books as the documents; students running the notebook; ColPali as deck frames
only, precomputed on Colab, or a vendor API with a new key; comparing three page embedders; the whole 620-page yearbook
for RAG (instructor: a few sections); real scans only; keeping the session inside `llms/04_rag/`, or shifting the
theory folders once per session.

**What would change this.** The 2025 spreadsheets not matching the PDF tables (then the table key needs hand checks);
Tesseract or Docling failing to run on this laptop in reasonable time; the embedding run priced well above the
estimate; video 12 not built in time (then notebook part D waits and the deck's RAG section uses cited numbers).

---

## #132 - A "Cloud AI platforms" practical joins the industry block as video 15

**Date:** 2026-12-10 · **Status:** active (planned, not built).

**Decision.** The LLM part gets one more practical, "Cloud AI platforms" (the same app on Azure OpenAI, AWS Bedrock or
Google Vertex: keys and roles, region and data location, quotas, price against OpenRouter, default content filters),
as video 15, right before "Ship it", which moves to 16; theory starts at 17. The industry block grows from three
sessions to four. Recorded in `llms/TWO_STREAMS_PROPOSAL.html` (node `bc`), instructor's answer Q66.

**Why.** A search of every LLM deck and notebook found zero mentions of Azure OpenAI, Bedrock or Vertex, while the
2026-10-28 job snapshot (`_knowledge/ml_job_market/results/skills_2026-10-28.json`) has Azure 46, AWS 45 and GCP 44 of
74 Armenian postings, the top skills there after English, Python and LLMs (globally 39, 38 and 28 of 78 LLM postings).
Placed before shipping so the deploy can use the same platform.

**Alternatives rejected** (offered with it, Q66-Q67, not picked): tracing and monitoring, serving open models with vLLM,
privacy and the EU AI Act, a framework plus a vector database, sandboxed code-running agents, high-volume jobs. Earlier
in the same conversation: an evals/guardrails/structured-output layer, and industry project types built from sessions
already taught (the instructor wanted what is missing entirely, not recombinations).

**What would change this.** Which platform, how students get access and who pays (open when it is built); if no
platform can give students access without a card, the session becomes a demo by the instructor.

---

## #131 - Decks 10-11 say "withdrawal" where the data and measurements say "recall"

**Date:** 2026-12-04 · **Status:** active.

**Decision.** The product event in deck 11's archive is shown as a "withdrawal" (withdrawal notices WD-2019-02,
WD-2023-07; the question "...that led to a withdrawal?") on slides and figure labels, in deck 11 and on deck 10's last
graph slide. `l44_data.py`, `l44_probe_claims.py`, both LLM extractions and every number still use "recall" / RC-...;
`l44_figs.show()` renames labels at draw time. One gray line on "What the new chunks look like" says so (instructor,
Q56: "just change recall to withdrawal, dont recompute staff, just note it - this is a teaching lecture, not a paper").

**Why.** Students meet recall@k in deck 10, and deck 11 said "recall" for the product event on about a dozen slides
("walk 2 hops from the recalls"). Re-running the texts would cost little money (~$0.07 for both extractions) but would
move every number on those slides, for a word change.

**Alternatives rejected.** Rename in the data and re-measure (consistent, but numbers move; the instructor declined).
Keep "recall" and add a "product recall, not the metric" line (the clash stays on every slide). Deck 08's manual chunk
"withdrawn from service after the 2019 recall" stays as written: deck 08 is taught, and the clash with WD-2019-02 now
illustrates the entity-resolution point.

**What would change this.** Anyone re-running `l44_probe_claims.py` or `l44_extract.py` on renamed texts (then rename
the data too and drop `show()`), or a student confused by the gray note.

---

## #130 - Deck 09 quotes Anthropic's no-context hybrid numbers, transcribed from their appendix chart, and explains HNSW without a new package

**Date:** 2026-12-02 · **Status:** active.

**Decision.** Deck 09's evidence for hybrid search at scale is the per-dataset "embeddings" vs "embeddings + BM25"
comparison in Appendix II of Anthropic's "Introducing Contextual Retrieval" (19 Sep 2024), transcribed by hand from
the chart into `py_src/l42_anthropic_fig.py` (record: `results/l42_anthropic_appendix.json`, fig `l42_23`). The
script raises unless the Gemini text-004 averages reproduce the post's headline 5.7 / 3.7 / 2.9 / 1.9. The HNSW
frames (top-k with the ef beam, where the layers come from) use the published rule, plain arithmetic and the pgvector
and hnswlib documentation, with no ANN package added to `ma` (instructor, Q52: "illustrative is fine, just make your
point").

**Why.** The old line ("embeddings alone 3.7%, with BM25 2.9%") compared two *contextual* configurations, so it did
not show what BM25 adds to plain embeddings. The appendix does: 5.7% -> 5.0% for their best embedder, 11.7% -> 6.8%
for Cohere multilingual v3; BM25 made it worse in 5 of 30 dataset-embedder pairs, including vague code questions,
which matches our own-words set. The headline check catches a misread bar in the four configurations it covers.

**Alternatives rejected.** Quoting only the post's headline numbers (they all include the context step). Adding
`faiss-cpu==1.16.0` to measure a real HNSW index (a Windows wheel exists; the instructor did not want it for this
point). hnswlib (no wheels, last release 2023).

**What would change this.** Anthropic publishing the appendix numbers as a table (replace the transcription), or a
reviewer finding a bar that the headline check cannot see (the two "embeddings + BM25" columns are not covered by it).

---

## #129 - Deck 10 shows real model outputs where it says "measured", labels illustrations, and decks 09 and 10 share one revision text

**Date:** 2026-12-02 · **Status:** active.

**Decision.** In deck 10 (RAG lecture 3), answer relevance and HyDE now use the real GPT-4o mini and GPT-6.1 Terra
outputs saved by `py_src/l43_review_probe.py` (`results/l43_review_probe.json`), instead of hand-written stand-ins.
The cold-open answer and the two-search question stay illustrations, labelled as such (instructor, Q17, Q19). The
citation check (C6) and the reference-answer metrics (C10) are explained, with one example worked by hand, and not run
(Q44, Q46). Deck 09's two revisions now use deck 10's wording (2.5 bar held throughout, against 2.5 then 3.2), with the
date kept as metadata (Q26). `l42_data` raises if the two drift apart.

**Why.** The slides called the hand-written inputs measurements, and real models disagreed with them. On HyDE the
hand-written passage ranked the answer first under both methods; real passages moved embeddings only from rank 4 to 3
and BM25 from tied last to 5 and 8. On answer relevance the gap is 0.957 vs 0.845 (it was 0.948 vs 0.790). Deck 09 said rev 2 was
"2.0 bar for the whole cycle", deck 10 said "2.5 bar". With the shared text deck 09's numbers are a 0.003 gap (it was 0.008), superseded still higher,
and the cross-encoder date test keeps its 2, 2, 4, 4 winners. Spend: none new (the probe's $0.0029 was in the
first review).

**Alternatives rejected.** Rebuilding the cold open on the one real failure, with the dates stripped (recommended,
declined: the instructor prefers the clear illustration). Replacing the two-search question with an answerable one
(declined, same reason). Changing deck 10's revisions instead of deck 09's, which would reopen deck 10's whole cold open.
Running an NLI model or a judge for the citation and reference frames: a new model choice for one slide, and the
instructor asked for explanation only.

**What would change this.** A request to measure the citation check or the reference metrics, or a cold open that
needs a real failure (for example, a version of the corpus without dates in the text).

## #128 - Deck 09 measures everything on two question sets, and reranks with a real cross-encoder

**Date:** 2026-12-02 · **Status:** active. Revisits #127: its "The repairs, measured" frame is removed (the
instructor called picking seven repairs on the test questions overfitting); the code and
`results/l42_fusion_repairs.json` stay as the record.

**Decision.** `l42_data.OWN_WORDS_QUERIES` asks the same 16 needs as `EVAL_QUERIES` with no content word of the answer
chunk, written by Claude at the instructor's request (Q36) and committed (a776a8a7) before any retrieval was measured on
it. Every hybrid result in deck 09 is shown on both sets. Reranking uses `cross-encoder/ms-marco-MiniLM-L6-v2`
(instructor's pick, Q38) instead of the e5 stand-in. The statistical keyword extractors and ColBERT move to the appendix
(Q37, Q39).

**Why.** The old set flattered BM25: 14 of 16 questions share a content word with their answer. On the own-words set
(MRR) BM25 falls from 0.837 to 0.206, embeddings from 0.922 to 0.613, RRF from 0.913 to 0.358, and the methods
disagree on 12 of 16 instead of 1. The real cross-encoder: 1.3 s per 100 pairs on the laptop CPU (the stand-in said
3 s); reranking the top 10 gives 0.922 -> 0.906 and 0.613 -> 0.634. Searching found no production RAG system that runs
RAKE/YAKE/KeyBERT on the question; LLM rewriting is what frameworks do. No API spend.

**Alternatives rejected.** GPT-4o mini writing the paraphrases under a fixed prompt (offered; the instructor asked Claude
to write them); replacing the 16 instead of adding 16 (loses the contrast); `bge-reranker-v2-m3` (multilingual, but a
2.3 GB download and slow on this CPU).

**What would change this.** A real question log from the factory (then measure on that instead of either set), or an
Armenian corpus, where a multilingual reranker becomes necessary.

## #127 - Deck 09's keyword experiment uses logged LLM replies, and its fusion repairs are measured

**Date:** 2026-12-01 · **Status:** revisited 2026-12-02 (#128). Replaces the hand-written "LLM keywords" stand-in (Q48, 2026-11-19).

**Decision.** `l42_llm_keywords.py` asks GPT-4o mini (the slide's model, temperature 0) and GPT-6.1 Terra (cross-check)
with the prompt printed on the slide; prompt, models and "use the reply verbatim" were fixed before the calls. The
figure adds a no-extractor baseline, the user's last sentence alone. "Why fusion lost here" shows BM25's real ranking,
and a new frame, "The repairs, measured", gives every repair's number.

**Why.** Ranks of the answer (BM25 / embeddings): whole message 2/2, RAKE 2/3, YAKE 2/2, KeyBERT 1/2, GPT-4o mini 2/2,
GPT-6.1 Terra 1/1, last sentence 1/1. The stand-in's 3/1 came from writing `pressure` twice; written once it is 1/1.
The fusion frame claimed every BM25 score was 0.000 (16 of 18 are above zero, best 1.924) and recommended top-k
fusion, which gives MRR 0.912 / 0.917 / 0.914 against 0.922 for embeddings alone. Only "no stopwords and no vote for
zero scores" reaches 0.922. Spend: $0.0002.

**Alternatives rejected.** Deduplicating the stand-in (still not a model's output); more models or repeats (one
question, a teaching deck; the slide says it is one question).

**What would change this.** A question set instead of one question, or a repair that beats embeddings alone.

## #126 - Deck 11 is video 11 and covers graph RAG and chunk fixes; everything after it moves one later

**Date:** 2026-11-27 · **Status:** active. Revisits #125's scope and #120's numbering.

**Decision.** The instructor's answers the same evening: Q2, deck 11 is taught as **video 11**, so the RAG practical
becomes video 12, the industry block (vision and documents, voice, shipping it) 13-15, and theory starts at 16
(`llms/TWO_STREAMS_PROPOSAL.html` renumbered). Q3, the deck keeps **graph RAG and the chunk fixes**; self-checking
pipelines, long context and attacks are parked verbatim in `llms/04_rag/parked/11_rag_advanced_sections_3-5.tex`
(`DEFERRED_TODO.md`). Q4, three additions: a by-hand modularity frame (two triangles and a bridge, 0.357 / 0 /
-0.214, asserted against networkx in `l44_figs.py`), one ColPali frame in the chunk section (ViDoRe 81.3 vs 67.0
nDCG@5), and a short section on retrieval as agent memory (MemGPT 2023, Mem0 2025). Deck: 37 pages.

**Why.** Instructor's choice from the options offered. ColPali here overlaps video 13 a little on purpose: one frame
that motivates it, with the full treatment left to that session.

**Alternatives rejected.** Deck 11 after the practical, or as a bonus deck (Q2); all five sections, or a split into
two decks (Q3).

**What would change this.** The vision session taking ColPali in full and wanting the frame removed here; time
pressure on the industry block.

## #125 - A fourth RAG deck, `llms/04_rag/11_rag_advanced` (graph RAG and beyond), drafted; its graph claims are measured on LLM-built graphs

**Date:** 2026-11-27 · **Status:** active; scope and video number revisited by #126 the same day (interview and
outline approval were skipped on his instruction "search up on graph rag and other topics ... start to put them in a
new deck 11_").

**Decision.** Deck 11 covers graph RAG (extraction, entity resolution, local and global search, communities,
Personalized PageRank, the benchmark evidence for and against), chunks that lost their context (contextual retrieval,
late chunking, small-to-big, RAPTOR), self-checking pipelines (Adaptive-RAG, CRAG, Self-RAG, deep research), long
context vs RAG (CAG, Self-Route), and attacks (poisoning, indirect prompt injection). Every claim about what graph RAG
does on the factory archive comes from graphs that real LLMs extracted from the 38 chunks (gpt-4o-mini $0.0061,
GPT-6.1 Terra $0.0634, ledger `llms/04_rag/results/l44_calls.jsonl`); the hand-written graph is used only to teach the
mechanics and is labelled as hand-written. Page-image retrieval (ColPali) is left to the vision-and-documents session
(#120).

**Why.** The first draft compared measured top-k retrieval against a walk over the hand-written graph, so the graph's
4/4 was built in (flagged by the session's heads-up note). The real extractions changed the lesson: 94-99 entities
instead of 27, in-between nodes, "RC-2019-02" and "2019 recall" as two nodes; a 2-hop walk finds 0-1 of 4 suppliers,
while recall nodes + neighbours -> their chunks finds 4 of 4 with 0 wrong for both models. The benchmark evidence (Han
et al. 2025, GraphRAG-Bench 2025) shows graph RAG tying or losing on single facts and winning on chains and summaries,
so the deck presents both.

**Alternatives rejected.** Keep the hand-written graph as the comparison (the result would be an assumption). Spread
the topics over decks 08-10 (they are taught next; changing them now would disturb the lectures). Include ColPali here
(it overlaps the planned vision session).

**What would change this.** The instructor's interview: video number (as video 11 it moves the RAG practical to 12),
scope (sections 4 and 5 could stand alone), or a wish to see a by-hand modularity example or raw extraction JSON.

## #124 - The course environment `ma` is a pinned uv project (`ma/pyproject.toml`, `ma/uv.lock`, venv in `ma/.venv/`)

**Date:** 2026-11-26 · **Status:** active.

**Decision.** `ma` is rebuilt as a uv project whose dependencies are the third-party packages the repo's build areas
import (`llms/`, `ml/`, `math/`, `non_essential/`, `_knowledge/`, root scripts), each pinned with `==` and locked. Versions
known from the old environment are kept (openai 2.6.1, mcp 2.3.0, tavily-python 0.8.5, python-dotenv 1.1.1, pandas
2.3.2, plotly 6.3.0, statsmodels 0.14.5, nbformat 5.10.4, nbclient 0.11.0, pytest 9.2.0, requests 2.32.5, ipykernel
6.30.1); the rest are what uv resolved on 26 Nov. The interpreter path is now `ma/.venv/Scripts/python.exe` (updated in
283 live files; history keeps the old path). New packages go in with `uv add --project ma --bounds exact`.

**Why.** A disk cleanup on 2026-11-25 deleted the old environment (3.46 GB: `Lib`, `Scripts`, `Include`, `share`,
`pyvenv.cfg`), recorded in the disk-space-hunt skill as "a forgotten venv built inside the uv project folder". It was the
venv every script in this repo runs on, installed by hand over a year and never pinned, so its exact contents could not
be restored. Instructor, Q69: "Rebuild, pinned in pyproject". A locked uv project makes the next loss one command
(`uv sync --project ma`) and puts the venv where uv tools expect one. The instructor declined a "never delete" note in
the cleanup skill (Q70).

**Left out on purpose.** Packages only one-off scripts or single old notebooks import, which are heavy or pull
conflicting stacks: tensorflow (4 files), prophet, wandb, gradio, rasterio and pystac-client (one Sevan fetch script),
pillow-heif (one photo script), gensim (in the old `ma/pyproject.toml`, imported nowhere). Students' notebooks in
`python/` and `python_libs/` keep installing their own extras.

**Alternatives rejected.** Rebuilding the plain venv at `ma/Scripts/` by hand (no doc changes, but still not
reproducible, Q69). Leaving it broken until needed.

**What would change this.** A script that needs one of the left-out packages often enough to justify its size: add it
with `uv add --project ma --bounds exact`.

---

## #123 - The Kargin agent session is part of the tools topic: `llms/03_tools_agents/07_kargin_agent/`, one website page for videos 05-07

**Date:** 2026-11-26 · **Status:** active. Supersedes the folder part of #121 (`llms/04_kargin_agent/`, RAG in
`05_rag`, LLM folders 06-17); the lesson itself, #122's project and the video numbers are unchanged.

**Decision.** `llms/04_kargin_agent/` moved to `llms/03_tools_agents/07_kargin_agent/`; `05_rag` went back to `04_rag`
and the LLM folders back to 05-16 (references updated in 56 live files; history files keep the old names). The website
has one page for the topic, `03_tools_agents/tools_agents.qmd`, with sections 05, 06 and 07; the separate Kargin page was
removed the day after it went up. `sketch_finder/` sits one folder deeper, so its `config.ENV_FILES` and the notebook
builder's `REPO_ROOT` look one level higher, and its `.venv` was reinstalled (its launchers held the old path).

**Why.** Instructor: "04 kargin agent can be part of tools agent, its not a separate topic", then Q68 "Move the folder
too", so folder numbers match the site's topic numbers again. Checked after the move: 23 tests pass, `sketch-finder`
runs, both keys load from the course `.env`.

**Alternatives rejected.** Merging only the website page and keeping `04_kargin_agent/` (fewer changes, but folder and
topic numbers would disagree).

**What would change this.** Nothing expected. The rule behind it is now in CONVENTIONS (a practical lives in its topic's
folder).

---

## #122 - Video 07's code is a small Python package, `llms/04_kargin_agent/sketch_finder/`; the notebook tours it; the class model is Sol

**Date:** 2026-11-24 · **Status:** active. Revises #121's "notebook only" and its class model (Terra).

**Decision.** The agent lives in a uv project: `pyproject.toml` with exact pins (openai 2.6.1, mcp 2.3.0, tavily-python
0.8.5, python-dotenv 1.1.1; dev pytest 9.2.0; a `maintainer` group with pandas for `scripts/build_questions.py`),
`src/sketch_finder/` split into `config`, `database`, `tools`, `agent`, `evaluate`, `ledger`, `server`, `cli`, 23 tests
with a tiny database and a fake model, a `sketch-finder` command (`build-db`, `ask`, `eval`, `serve`, `cost`), and a cost
ledger in `logs/calls.jsonl`. The notebook imports the package and prints each function's real source with `inspect`,
so the two cannot drift. The default model is GPT-6.1 Sol. pytest 9.2.0 was added to the `ma` venv so the notebook can
run the tests.

**Why.** Instructor: "for this project lets do it as a proper subfolder so that its more realistic and not just a single
jupyter notebook", then Q64 (small package), Q65 (notebook walks through the project), Q66 (tests, command line, eval
script, logging and ledger: all four). Sol (Q63) after the final test: 7/10 with 1 confident wrong sketch, against
Terra's 6/10 with 4, for about $0.006 more per question. Checked on 24 Nov: a fresh `uv sync` installs and the 23 tests
pass on its Python 3.14.8; `uv run --directory ... sketch-finder serve` starts as an MCP server and answers a client.
This departs from CONVENTIONS "helpers live in the notebook" on purpose: here the project is the lesson.

**Alternatives rejected.** A flat scripts folder (less like real projects), the package plus a Dockerfile (belongs to
video 14, shipping it), live coding in VS Code with a results-only notebook, no notebook (hard to follow on a projector),
keeping Terra (its confident wrong answers look bad live).

**What would change this.** Students who cannot get `uv sync` working in class (then run the notebook on the course
venv and keep the CLI as a demo). Sol becoming unavailable or much more expensive (Terra is the next pick).

---

## #121 - The next session (video 07) is a "find that sketch" agent over Kargin Haghordum, before the RAG lectures

**Date:** 2026-11-24 · **Status:** active; **taught 2026-11-25**; outline approved (Q60, `llms/04_kargin_agent/07_kargin_agent_OUTLINE.md`),
notebook built and executed, the instructor's check of the 20 questions pending. Class model: GPT-6.1 Terra (Q61,
chosen before the final comparison), **then Sol (Q63, #122)**; "notebook only" became a package plus a notebook (#122). **Final comparison** (Q62; 10 fresh hazy questions, regex tools, one run, $0.42):
Sol 7/10 with 1 wrong sketch, Terra 6/10 with 4 wrong, DeepSeek V4.1 Flash 5/10 with 0 wrong, Gemini 3 Flash 3/10 with 0
wrong, gpt-4o-mini 0/10 with 4 wrong. Only gpt-4o-mini is clearly separated (95% intervals). Terra's 4 confident wrong
answers are the reason to reconsider it. **Project 9 (#107) is dropped** (Q59), because video 07 builds its MCP
server in class. The instructor asked for the model to be chosen with ArmBench-LLM and for the lesson to teach why
benchmarks matter (Q58). On the 12 hazy questions: Sol (ArmBench #1) 9/12, DeepSeek V4.1 Flash (#2) 5/12, Gemini 3 Flash
(#5) 5/12, Terra (not on the board) 9/12 at half Sol's cost. Twelve questions cannot rank these (9/12 against 5/12:
Fisher p = 0.21), and ArmBench's top three are marked as supplied rounded scores, so the lesson says a benchmark
shortlists and your own test decides.

**Decision.** A notebook-only session builds an agent over the 654 unique sketches of `kargin_project`, with SQL, regex
and web-search tools, a known-answer question set, and an MCP server at the end. The regex tool reads dialogue and titles
only, so the generated summaries stay available for the RAG practical, which reruns the same questions. The RAG decks
become videos 08-10 in `llms/05_rag/`, and the LLM folders become 06-17.

**Why.** Instructor proposed a database agent and a regex search over a news site, picked Claude's merge of the two (P3,
"I like p3, let's do it"), then Q54-Q57. The data already exists and is public, and it combines structured fields with
free text. **The planned argument did not survive testing.** Claude had said regex fails on vague memories. On 12 sketches,
regex tools only, one run each: from plot summaries gpt-4o-mini 3/12, gpt-4.1-mini 5/12, GPT-6.1 Terra 11/12; from one
hazy sentence gpt-4o-mini 1/12, Terra 9/12. The lesson therefore says regex with a good model goes far, at about 7.6 tool
calls and $0.0075 a question, and leaves "can retrieval make the cheap model work?" for the RAG practical, unmeasured.
Scripts and raw results: `llms/04_kargin_agent/archive/2026-11-24_regex_premise/` (about $0.23).

**Alternatives rejected.** A plain database agent (a clean database gets one-shot SQL, so the loop barely shows). News
search over Infocom's 24,259 articles (runner-up; they came through a client's partner API, so they need its OK before
entering this public repo). A course assistant, a CSV analyst with code execution, a news fact-checker (P4-P6). Letting
the search tool read the summaries (Q54: removes the gap the RAG lectures start from).

**What would change this.** The hazy-question result not holding on the final question set, in either direction: if
Terra also fails on real fans' descriptions, the "regex goes far" framing is too strong; if the cheap model does well,
the handover to RAG needs another reason.

---

## #120 - After the RAG practical, a bounded industry block (vision and documents, voice, shipping it), then theory

**Date:** 2026-11-19 · **Status:** active; the order of the three sessions is a proposal. Plan page:
`llms/TWO_STREAMS_PROPOSAL.html`, section 0.

**Decision.** After the RAG lectures (videos 07-09) and the RAG practical (video 10, also the project kickoff), three more
industry sessions come before the theory run: vision and documents (11), voice in and out (12), shipping it (13). Then
LLM-3 to LLM-6, LLM-7 onward, while the projects run; local models after LLM-12, fine-tuning after LLM-13.

**Why.** Instructor: "i'd prefer to kind of do a ton of industry stuff before going back to theory, but i don't wanna
overdo it", then picked the three topics (Q52). Claude had recommended starting the projects and opening the box right
after the RAG practical; the instructor chose more applied work first, bounded at three sessions. Vision and documents
goes first because it extends RAG to real PDFs; shipping goes last because it ships a project with everything before it.

**Alternatives rejected.** Theory right after the RAG practical (Claude's recommendation; the instructor wanted more
industry first). Local models in this block (picked out; they land better after LLM-12's quantization). A longer
industry block ("don't overdo it").

**What would change this.** The projects needing a theory lecture earlier (a LoRA project blocked until LLM-13), or the
class losing the attention thread from the RNN chapter for too long.

---

## #119 - The RAG decks move into `llms/04_rag/` as videos 07-09, before they are taught; LLM folders move to 05-16

**Date:** 2026-11-18 · **Status:** active. Paths in entries before this one use the old names.

**Decision.** `ml/ch17_rag/` became `llms/04_rag/`; the decks were named by their planned video numbers:
`L41_rag_retrieval` -> `07_rag_retrieval`, `L42_rag_hybrid_rerank` -> `08_rag_hybrid_rerank`,
`L43_rag_generation_eval` -> `09_rag_generation_eval` (.tex, .pdf, `_notes.pdf`). The LLM folders
`04_embeddings_position` ... `15_anatomy_2026` became `05_` ... `16_`. Decks load `\input{../../ml/preamble}` now;
L43's "lecture 41 ... lecture 42" became "video 07 ... video 08"; every live reference was updated (figure scripts'
run commands, `extract_rag_papers.py`, `rag.qmd`, plans, `CLAUDE.md`). The figure scripts keep their `l41_` to
`l43_` names (internal; renaming them would touch every import for nothing).

**Why.** Instructor: "pls rename the files and folders so we're ready, no need to wait for the end" (the end of the
lectures), following the teaching-order scheme chosen in Q30 (#117).

**Alternatives rejected.** Rename after teaching, as with the tools decks (the instructor did not want to wait).
Keep the decks in `ml/ch17_rag/` and only rename the files (the RAG lectures are now part of the LLM block).

**What would change this.** If the RAG lectures are not taught next, the 07-09 numbers are wrong and need one more
rename; a practical inserted before them would shift every folder again (#117's warning).

---

## #118 - Next on the industry track: semantic search, then RAG (two sessions), embeddings as a black box

**Date:** 2026-11-18 · **Status:** active, **revised the same evening** at the scope interview: the slides are the
three built RAG decks **kept whole** (`ml/ch17_rag/L41`-`L43`, 55 + 59 + 55 frames; instructor, Q40: "keep all
slides for now, just check if anything can be improved there, not cut"), reviewed and improved but not condensed.
The practical (notebook) is planned later (Q23: "We plan the practical later"); decided for it so far: plain numpy
(Q24, 2026-11-16) and BM25 written by hand in numpy (Q26). Q23 embedding model and Q25 corpus wait for that.
Correction: the black-box intro to embeddings belongs to L41's "Finding chunks by meaning" section, not to LLM-3,
which is about token embeddings and defers embedding models ("Not this deck: embedding models").
**Review done the same night (Q41, Q42), nothing cut:** L41's "You already have most of this" claimed students saw
word vectors in LLM-2 (no taught deck shows them on a slide), so it became "Text becomes a vector", the black-box
intro; LLM-2/LLM-6 labels from the old order fixed; the Armenian-tax callback points to LLM-1; context windows
updated to 2026 (largest about 10M, Llama 4 Scout); L43 gets back LLM-11's frame "How to use a judge without lying
to yourself" (moved out on 2026-10-06; LLM-11 now comes later); callbacks added to Context7 (video 06), the agent
loop and the SQL homework (video 05), and OpenRouter's embeddings endpoint (video 04). L42 needed no change.

**Decision.** After the tools practical (videos 05-06), the next sessions are a semantic-search practical and a RAG
practical, in the tools practical's format (slides then a notebook, project-relevant). Embeddings get a short
"text becomes vectors; similar meaning, nearby vectors" intro taken from the first part of LLM-3; the full LLM-3 deck
(`llms/04_embeddings_position/`) moves after search and RAG, to open the box.

**Why.** Instructor (Q31): "maybe we proceed with indstry track and do something project relevant like we did with
tools", then picked this option. Of the applied skills not yet taught, RAG is named most in the course's job snapshot
(10 of 23 Armenian ML/AI companies, 54 of 71 worldwide LLM-role companies; agents rank higher but the tools practical
covered them), and search plus RAG start projects 1, 2 and 7. NEXT_STRETCH_OPTIONS.html found that only LLM-3's
first part is needed before search.

**Alternatives rejected.** LLM-3 first, then search and RAG (zero build work for the next class, but delays the
applied line a session). Evals for LLM apps first (smallest build, every project needs it; stays next in line).
Prompting that holds up (LLM-10; overlaps with the injection part of tools session 1).

**What would change this.** No time to build the notebook before the next class: teach LLM-3 (ready) in that slot.

---

## #117 - The tools practical becomes `llms/03_tools_agents/` (videos 05 and 06); LLM-3..LLM-14 folders move up by one

**Date:** 2026-11-18 · **Status:** active. Paths in entries before this one use the old names.

**Decision.** After both tools sessions were taught (2026-11-18), `llms/tools_agents/` became `llms/03_tools_agents/`
and the folders `03_embeddings_position` ... `14_anatomy_2026` became `04_embeddings_position` ...
`15_anatomy_2026`. Files were named by video number: `xx_tools_1.*` -> `05_tool_calls.*`, `xx_tools_2.*` ->
`06_mcp_skills.*` (decks, `_notes.pdf`, and each session's notebook `NN_..._solution.ipynb` with the same number as
its deck), outline -> `05_06_tools_agents_OUTLINE.md`. Every live reference was updated (README, plans, figure
scripts' docstrings, `attention.qmd` links, `CLAUDE.md`); history (`_work_sessions/`, `_learnings/`, older
DECISIONS entries, `docs/`) was not.

**Why.** Instructor: "if this is not in a folder, please put it in its folder. So like we had 01 tokenization, 02
decoding, and now 03 is this". Asked (Q30) how, with 03 taken, they chose to shift the rest over `02b_tools_agents`
or a second 03. A notebook sharing its deck's number was Claude's pick ("just pick some stuff"): each session was one
video with its deck and notebook.

**Alternatives rejected.** `02b_tools_agents/` (nothing else moves, folder number keeps matching LLM-N; the instructor
preferred plain teaching-order numbers). `03_tools_agents/` next to `03_embeddings_position/` (two 03s).

**What would change this.** The next practical folder (semantic search) would shift 04-15 again; putting a practical
inside the folder of the deck it follows (as `04_llm_api.ipynb` sits in `02_decoding/`) avoids that.

---

## #116 - New notebooks call APIs directly: no record/replay layer like the tools practical's `recorder.py`

**Date:** 2026-11-18 · **Status:** active. The tools practical (`llms/03_tools_agents/`) keeps its recorder for now
(no time to remove it before class); whether to strip it is a question for the notebook-conventions interview
parked in `DEFERRED_TODO.md`.

**Decision.** Notebooks that call a model or a live API call it directly in the cell. No module that saves every
model reply and tool result and plays them back on re-execution.

**Why.** Instructor, after `recorder.py` was explained: "it complicates the codebase pls dont use it next time".
Each demo had to go through `rec.demo(...)`, `demo.model(...)`, `demo.tool(...)` and `demo.save()` instead of plain
`client.chat.completions.create(...)` and a function call, and the notebook needed a page of explanation for
machinery that has nothing to do with the topic.

**Alternatives rejected.** Keep the recorder in every API notebook (it kept the outputs in line with the text and
slides, and made re-execution free and offline, but the cost in readability was judged too high). `vcrpy` cassettes
(a library instead of hand-written code, but still a layer every cell goes through).

**What would change this.** A notebook whose re-run outputs must match the slides exactly and cannot be kept in
line by wording the text around "in the run on DATE"; ask the instructor first.

---

## #115 - After B0 the LLM part builds first: the next practical topic is tool calls, MCP, skills and orchestration

**Date:** 2026-11-12 · **Status:** active; **built 2026-11-12** in `llms/tools_agents/` (two decks, two executed
notebooks, `server.py`, `skills/`, saved runs; outline `xx_tools_agents_OUTLINE.md` lists the files and what the build
found), after a review of the outline by Claude Fable. Answers Q5 of `llms/NEXT_STRETCH_OPTIONS.html` with option B;
replaces #114's practical, which was shelved the same day.

**Decision.** The LLM part keeps the model a black box for the next stretch and teaches building: the next session
is a practical topic (slides plus code, or a notebook with markdown) on tool calls, MCP, skills and orchestration.
LLM-3 Embeddings comes before search and RAG; the transformer run (LLM-4 to LLM-6) follows the applied block.

**Why.** Instructor: "i agree, lets do tool calls, mcp, skills, orchestration as next one". The options page found
that none of the nine projects needs transformer internals to be built, that agents are the most-asked skill in the
job snapshot (12 of 23 Armenian ML/AI companies, 59 of 71 worldwide LLM-role companies), and that finishing LLM-3 to
LLM-6 first would delay tool calling by 4 sessions and RAG by 3.

**Scope (interview, same day).** Two sessions: (1) "the model decides, your code does" (direct orchestration, tool
calls by hand, the loop), (2) MCP, skills, workflow and multi-agent orchestration, security. Slides first (L44 plus
new frames), then a notebook. Tools: Yerevan weather (Open-Meteo, keyless) and a web-search tool on **Tavily**
(instructor pick over ddgs, which is unofficial and throttles, and over OpenRouter's built-in search, which students
would not write themselves; Tavily's SDK also has a rate-limited keyless mode). Files in a new unnumbered folder
`llms/tools_agents/` (numbering it would mean another renumber like #113). A real MCP client appears as an instructor
demo; students stay in the notebook, where the MCP SDK v2 runs server and client in one kernel.

**Alternatives rejected.** Opening the box first (LLM-3 to LLM-6, option A); alternating one to one (option C, the
two-streams plan as drawn). One session for all four topics (too thin for MCP and skills). A notebook-only format. A two-applied-to-one-theory rhythm (C') is identical for five sessions and stays open.

**What would change this.** Students stalling on tool calls because they do not know how the model sees roles and
tools (then a short LLM-9 chat-template recap moves up); the theory slot for LLM-4 to LLM-6 getting eaten.

---

## #114 - A practical after the API notebook: four models extract checked JSON from 148 staff.am job postings

**Date:** 2026-11-11 (first proposed 2026-11-09 as a student project) · **Status:** active; built 2026-11-11 (`xx_job_extraction_solution.ipynb`,
1,776 calls, $0.389; outline `llms/02_decoding/xx_job_extraction_OUTLINE.md`). Revisited 2026-11-11: GPT-6.1 Sol added
as a flagship comparison (see below). **Shelved 2026-11-12** (instructor: "i dont wanna do the project for job
postings, most likely"; chose "keep it, unlinked"): the files stay in `llms/02_decoding/`, not on the website; which
practical comes next instead is being decided.

**Addendum 2026-11-11 - a flagship, and a bug in the endpoint test.** The cheap models landed at or below the regex
(31-58% vs 56%), so the instructor asked for "one good model as well": GPT-6.1 Sol, strict pass only, low-effort
thinking (no temperature or logprobs on offer), 148 calls, $0.361. It scored 30.3% overall but 81.6% where it named a
level (the best), with 83 of 132 `not_stated`: a stronger model does not fix a key the text does not contain. Saved
run now 1,924 calls, $0.750. A probe of the four DeepSeek endpoints that failed "logprobs do not line up" showed two
broken ones (Morph: 19 entries for 57 tokens; Novita: 2 entries for another text) and two that only appended
DeepSeek's `<｜end▁of▁sentence｜>`, missing from our `END_MARKS`. Fixed in the code; the saved run keeps
`parasail/fast` ($0.45/$1.80 per 1M vs Cohere's $0.20/$0.66), and the notebook says so (section 4). Re-picking the
endpoint would mean redoing DeepSeek's 444 calls. Also corrected: the Armenian vs English split now counts letters
instead of trusting the scraper's `lang` field (11 of 148 differed): 31 Armenian, 116 English, 1 Russian.

**Decision.** An industry-style, in-class practical on the decoding folder, run by the instructor as a worked demo
(students do not work on it), taught after the API notebook. GPT-4o mini, DeepSeek V4.1 Flash, Gemma 4 26B (A4B)
and Llama 3.1 8B turn the 148 staff.am postings in `_knowledge/ml_job_market/data/` into schema-checked JSON
(seniority, minimum years, skills, salary, work mode). It measures a text-only regex baseline, prompt-for-JSON vs
a strict schema, a logprob-based review queue, Armenian (26) vs English (120), and temperature 0 run twice, with the
employer's own `level` field (132 filled) as the answer key. Estimated ~$0.22 per full run.

**Why.** The instructor asked for an industry-style project on the decoding folder, "not too big", then chose the
practical format ("we will do it as practical, students dont work on this one") and every model offered. The task
uses LLM-2's constrained decoding, logprobs and temperature 0 as tools; its data is already in the repo with a free
partial answer key. Rough keyword counts in the 2026-10-28 snapshot: structured extraction 8%, evals 45%, LLMOps
32% of 292 LinkedIn postings.

**Alternatives rejected.** A student portfolio project (the first draft, `job_extraction_hy.md`, deleted at the
instructor's request); a confidence highlighter, speculative decoding from scratch, generic JSON extraction
("more industry style"); a self-hosted inference server and an LLM gateway (offered, not picked); an
"Armenian-only" decoding mask (a probe showed Ministral 3B and Llama 3.1 8B already answer in Armenian script, 0%
foreign letters in 12 answers). Dropped from the measurement: reading model-vs-employer disagreements and
counting invented salaries. Kept out of scope: a deployed API or a review web page.

**What would change this.** The outline review; the four models' providers dropping logprobs or strict schemas; a
full run costing well over the estimate.

---

## #113 - The LLM part is renumbered to teaching order: decoding is LLM-2 in `llms/02_decoding/`, delivered decks take their playlist number

**Date:** 2026-11-09 · **Status:** active; follows #109 (decoding taught second). Supersedes the labels of
#68/#71 for LLM-2 to LLM-6 (the decks themselves are unchanged).

**Decision.** After teaching decoding (YouTube video 03, after 01 the tokenization lecture and 02 the tokenization
practical), the instructor asked that "tokenization [decoding] is actually 2nd and not 6th ... prefix should be
03_" and picked, by interview: folder `llms/06_decoding/` -> `llms/02_decoding/` with the deck files
`03_decoding.{tex,pdf}` + `03_decoding_notes.pdf`; the next four folders shift up by one (`03_embeddings_position`,
`04_attention`, `05_transformer_block`, `06_transformers_in_the_world`), their decks renamed `LLM3_` to `LLM6_`;
every LLM-x label renumbered to teaching order (decoding LLM-2, embeddings LLM-3, attention LLM-4, block LLM-5,
transformers LLM-6; LLM-1 and LLM-7 onward unchanged); the delivered tokenization deck renamed `01_tokenization.*`
(CONVENTIONS: taught decks carry their playlist number); the API notebook keeps `xx_` until it is taught. A
website page "03 Decoding" (`llms/02_decoding/decoding.qmd`) joins the LLM part.

**How.** Plain `mv` (not `git mv`, so another session's staged ch19 renames stay untouched in the index). A script
replaced folder paths and deck stems in every live pointer, and LLM-2..6 labels (simultaneous mapping) in slides
outside `%` comments, live scripts, website pages, both notebooks and their builders, and `llms/README.md`. Left
as written, because they record what was true then: this file, `_learnings/`, `_work_sessions/`, dated provenance
comments in the decks, the plans and outlines (`LLM_CHAPTER_PLAN.md` got a mapping note at the top),
`llms/00_shared/archive` and `sources`, `TWO_STREAMS_PROPOSAL.html`. Four figures with a drawn-in label were
redrawn (decoding, block, head scripts). Twelve decks recompiled; LLM-14 had only its labels changed (another
session has uncommitted edits in it, so its PDF was not rebuilt). Annotated notes PDFs (tokenization 653 strokes,
decoding 872) were moved, never rewritten, so they keep the old labels inside. The practical's "Next (LLM-2)" now
points to decoding.

**Alternatives rejected.** `03_decoding/` as the folder (the instructor wanted the topic number in the folder and
the playlist number on the files); renaming only the files (folder numbers out of teaching order); keeping the
LLM-x labels (they would contradict the order everywhere).

**What would change this.** Another reorder of the trunk (#105/#109); a decision to number folders by playlist
position instead of topic.

---

## #112 - LLM-2 is reviewed after the reorder: its callbacks follow LLM-6, and eight text-only spots become pictures (82 -> 90 pages)

**Date:** 2026-11-09 (work started 2026-11-06) · **Status:** active; follows #109 (LLM-2 now comes after
LLM-6 and B0). Reopens two "offered, not picked" items of #101: the gradient-step toy (offered 2026-10-27)
is now built; YaRN still gets no numbers or formulas (pictures only, per 2026-10-04).

**Decision.** The instructor asked to "check the embeddings chapter and similar to what we did here try
to improve it, no need for code parts". After a full review of the rendered deck, the instructor picked
every offered visual (interview, 2026-11-06):
- *Embedding half:* "Random at the start, organised at the end" (` coffee`, ` seven` in a random table,
  normal with spread 0.02, vs GPT-2's); "Why the pushes line up: a toy" (2-D bigram toy, output rows held
  still: Monday and Tuesday get the same first push, cosine -0.85 -> 0.99 after 200 steps);
  "Measured: same row in, different vectors out" (real GPT-2: 12 six-token sentences ending in ` bank`,
  1.00 going in, 0.80 within a meaning vs 0.54 across after block 12, each layer centred);
  "Not this deck: embedding models" (OpenAI text-embedding-3 1,536 / 3,072 numbers at $0.02 / $0.13 per
  1M tokens; Qwen3-Embedding-8B up to 4,096, top of multilingual MTEB in June 2025).
- *Position half:* "Stretch the clock" drawn (position interpolation slows every hand 8x, neighbours 57
  -> 7 degrees; YaRN slows only the slow hands) plus "Stretching in practice"; ALiBi (8 slopes 1/2 to
  1/256, from the paper's section 3) and NoPE (the look-back triangle) as two frames; a RULER chart
  (claimed vs effective length) plus "Context rot, and what to take away"; attention sinks as two frames,
  StreamingLLM's real Figure 2 (layer 0 and layer 2 heatmaps cropped from the arXiv source) and its
  Table 1 perplexities as bars (5.40 / 5.60 / 5,158).
- *Fixes without asking:* title and map caption say "after LLM-6"; the tying frame pays off LLM-6's
  promise (its 50,257 logits are h times every row); NoPE links to LLM-6's one-token-at-a-time
  generation; why neighbours use the angle (row lengths 2.45 to 6.32); why RoPE leaves v alone; the
  overview figure's overlapping y label; View 1-3 redrawn as single panels instead of crops; the
  address-leak label that sat on its axis. `save()` now writes PDFs without CreationDate.

**Why.** The order change made "LLM-1 ended with integers ... (LLM-5, then LLM-6)" stale, and LLM-6
promised (slide 119) that LLM-2 to LLM-5 explain where its logits come from. Six frames were text where a
picture shows the mechanism (the same complaint the instructor made about LLM-6's speculative-decoding
frames). Students meet "embeddings" next as embedding APIs for RAG, a different thing from the input
table, so one frame separates the two. GPT-2's weights were downloaded again (~550 MB, HF cache;
`HF_HUB_DISABLE_XET=1` was needed: the xet path returned 404 for the `gpt2` alias).

**Alternatives rejected.** Measuring "bank" on raw cosines: every last-layer vector of GPT-2 points the
same way (river vs money 0.99 raw), so each layer's average over an ordinary paragraph is subtracted, and
the slide says so. The RULER chart with only the RULER team's own rows: all 2023-2024, it read as if 2024
were today (a "you should know" note, checked against the leaderboard); two 2025 rows the model makers
reported (Qwen2.5-14B-1M >128K, Qwen3-8B 64K) are added, hatched and marked. ` Monday` for the
random-vs-trained picture: the next frame asks students to predict Monday's neighbours. The paper's small
layer 9-31 panels: they would print below 5 pt.

**Student review (2026-11-09, applied).** One Sonnet agent on the rendered slides (~179k tokens). Fixed: the
"never moves" vs drifting-glitch-token contradiction, mixed 0/1-based slot numbers, RoPE's "two reasons it
won" (sinusoids are parameter-free too), Llama 3.1's factor 8 from 8,192 (= 65,536, not its 131,072), the
sinks figure's pre-softmax scores, NoPE's look-back pointer, and short whys (128-number queries, the base,
NoPE's count via attention variance, Chi et al. 2023; Test 2 holds even for slot 0, 1,997 of 2,000). Not
applied: cuts the instructor rejected before. The deck is LLM-3 since #113.

**What would change this.** A new frame proving confusing in class; the embedding prices or leaderboard
changing before delivery (recheck); the course moving embeddings before decoding again.

---

## #111 - B0 is a notebook (`xx_llm_api_solution.ipynb`) on pinned providers; LLM-6 answers a nine-point instructor review and gains prompt caching

**Date:** 2026-11-06 · **Status:** active, revisited 2026-11-11 (renamed `llms/02_decoding/04_llm_api.ipynb` after
it was taught as video 04, the playlist-number prefix of CONVENTIONS; "solution" dropped at the instructor's word; the
ledger became `results/04_api_ledger.json` too); answers #109's open "B0 format" (instructor: "actually no, just build a
small notebook which well use and add a few notes on openrouter there").

**Decision.** B0 is `llms/06_decoding/xx_llm_api_solution.ipynb`, built and executed by `py_src/build_api_nb.py`
(the practical 02 pattern: solution only, many small cells, prose written after the run, ledger in
`results/xx_api_ledger.json`, HTML export). Ten sections: first call (raw HTTP, SDK, generation stats), OpenRouter
and its providers, tokens and cost (Armenian), stateless chat, every LLM-6 knob live, streaming, prompt caching,
locked knobs and reasoning tokens, errors, the cost summary and field table. **Experiments that compare answers
pin one provider with fallbacks off** (instructor endorsed the "you should know" note: routed calls can reach
different companies). LLM-6 grows from 59 to 74 pages: "autoregressive" named; why stop strings (a real agent run);
log-probabilities in two frames; beam search step by step (3-step toy) plus "does the beam width matter"; temperature
extremes (table, five-panel figure, real outputs); the ayb streaming frame removed; four new speculative-decoding
frames; two prompt-caching frames.

**Why.** Measured before writing (2026-11-06, $0.005 of exploration, then $0.003 for the notebook run): Llama 3.1 8B
is served by four providers with different weights (fp8 / bf16), knobs and prices (up to 11x); at temperature 0,
routed calls split by provider (Cloudflare vs DeepInfra) and a pinned provider still gave 2 answers in 8; Llama
falls apart already at T = 1.5, and at T = 2 top-k 5 and min-p 0.1 rescue it while top-p 0.9 does not; without a
stop string Llama invents the tool's "Observation"; GPT-4o mini's cache cut a repeated 3,310-token prompt to 53% of
the price, one changed sentence at the top to 0% cached. Speculative-decoding and beam-width facts from primary
sources (one research agent, ~180k tokens): Holtzman's Figure 2 states no beam width (examples b = 16, 32);
Stahlberg & Byrne: 51.8% of sentences have the empty translation as the model's best.

**Student review (same day, instructor: "pls do a review first").** One Sonnet agent on the rendered PNGs (~150k
tokens). Applied: an overclaim ("the previous slide's 98%, for real"), the unnamed provider behind the knob-order
inference, two speculative-decoding figures that used different examples, and seven missing one-clause "whys"
(pass cost, identical prefix, watermark key, negative-logit penalty, length correction vs the raw-score 51.8%,
"agent", perplexity). Offered, not applied: a real probability-trap figure, three worked examples, two cuts.
Rejected: cutting the temperature-extremes figure and the industry table, which the instructor asked for.
Then, by interview: the probability-trap schematic replaced by Holtzman et al.'s real Figure 2 (from the arXiv
source, `00_shared/fig/borrowed/paper/`); no by-hand worked examples, one visual instead ("Repetition penalties,
seen"); the poem frame kept and the seed frame folded into temperature 0; the API notebook stays solution-only.

**Alternatives rejected.** OpenRouter code and outputs as slides (the instructor's first idea, withdrawn in the same
message for a notebook). Routed (unpinned) calls for the temperature-0 and seed demos: they mix two effects. Keeping
the one-picture beam tree: it showed the result, not the procedure the instructor asked to see.

**What would change this.** A re-run whose sampled texts no longer match the prose (the builder's docstring says to
re-read and fix it); OpenRouter dropping a model or the provider that supports logprobs (`cheapest()` then raises).

---

## #110 - The first API session (B0) calls models through OpenRouter with the `openai` SDK

**Date:** 2026-11-06 · **Status:** active; answers #105's Q3 for B0 (instructor picked it from three options).
B0's format (notebook, deck or both) and its contents are still open.

**Decision.** B0, the first session where students call a model API (right after LLM-6, #109), uses the `openai`
Python SDK pointed at OpenRouter (`base_url="https://openrouter.ai/api/v1"`), one OpenRouter key.

**Why.** One key reaches open models, where every LLM-6 knob is a real request field, and closed ones, where the
knobs are locked. OpenRouter's parameter list (docs read via Context7, 2026-11-06) includes `temperature`,
`top_p`, `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`, `stop`,
`max_tokens`, `logprobs`, `top_logprobs`, `response_format`, `structured_outputs`. Practical 02 already calls
models this way (#104). The same client later points at a local server (Ollama, llama.cpp and vLLM all speak
the OpenAI-style interface), so the interface survives a switch of provider.

**Watch-out for the build.** OpenRouter's docs say a provider that does not support a parameter **ignores it
silently** unless the request sets `provider.require_parameters: true`; Claude Opus 4.7 and Sonnet 5 silently
ignore `temperature`, `top_p` and `top_k`, and Haiku 5.5 rejects any non-default temperature. B0 must set
`require_parameters` for the knob demos, and the silent ignore is itself worth showing.

**Alternatives rejected.** OpenAI directly: students know the SDK from `python_libs/01`, but there is no
`top_k` or `min_p` and only OpenAI's models. Local only (Ollama or llama.cpp): free and every knob works, but slow
on student laptops, and it reopens #74.

**What would change this.** Students having to make the calls themselves without paying (then a free tier or a
local runtime); OpenRouter dropping the open models whose providers support `logprobs`, `top_k` and `min_p`.

---

## #109 - LLM-6 Decoding is taught right after LLM-1 and its practical: the input side, then the output side

**Date:** 2026-11-06 · **Status:** active; reopens #67's left-to-right order for this one deck and changes the
shared trunk of #105 (LLM-1, practical 02, LLM-2, LLM-6, B0 -> LLM-1, practical 02, LLM-6, B0). What follows B0
is open (instructor: "decide later").

**Decision.** Order: LLM-1 Tokenization -> practical 02 -> LLM-6 Decoding -> B0, a first API call that treats the
model as magic (#110). LLM-2 to LLM-5 open the box afterwards. Edits: `llm_roadmap.py` puts `decoding` second in
`SESSIONS` (maps re-rendered, and the script now saves without `CreationDate`); LLM-6's map caption, title line,
recap ([54]'s generation loop instead of LLM-5), speculative-decoding line ("a transformer predicts at every
position at once (how: LLM-3)") and closing frame (B0 instead of LLM-7); LLM-1's closing frame points to
LLM-6; LLM-5's closing frame points to LLM-7 and one "starts" became "started".

**Why.** Instructor: "kind of like we did input now lets do output story + after this we can use llms via api by
considering them magic for now". LLM-6 already treats the model as a box that hands back a distribution; only
four spots leaned on LLM-3 to LLM-5 (counted 2026-11-06), and the faded middle of the map shows the black box.
Students get to the API two sessions sooner, and every request field is then something they have seen.

**Alternatives rejected.** #105's trunk with LLM-2 before LLM-6 (the instructor chose decoding straight after the
practical). Moving speculative decoding out of LLM-6 to after LLM-3, since it uses "all positions in one pass":
instructor, "regarding speculative decoding, i want it here"; it keeps a forward pointer instead.

**What would change this.** Students in LLM-6 stalling on "where do the logits come from" (then one recap frame on
the box's output, or LLM-2 first after all).

---

## #108 - LLM-3 gets the creature toy as real matrices (d_k = 2), after three declined offers

**Date:** 2026-10-28 · **Status:** active; revisits the "not applied" lines of #101 and #103 (the
instructor, after the fourth student review asked for it: "i want it").

**Decision.** Four frames on the same three toy vectors with $d_k = 2$:
$W_Q = [[0.5, 0, 0, 1], [0, 0.5, 0.5, 0.5]]$, $W_K = [[1, 0, 0, 0], [0, 0.5, 0.5, -0.5]]$, $W_V$ as
before. "A real $W_Q$ is a matrix" (creature's $q = (2, 1)$ and fluffy's $k = (1, 0.5)$, each row's
dot product written out) and "scores from 2-number queries and keys" ($1.77, 1.77, -0.71 \to 0.48,
0.48, 0.04$) close piece 1; "the whole line as matrices" (X -> Q, K, V -> scores -> softmax -> AV)
follows "Putting it together"; "Run the 10 lines on the toy" follows the code, and its printout
comes from the slide's own function in `attention_figs.py` (`mat_toy`), asserted.

**Why.** Every review since 10-05 asked for it in some form; review 4 named the gap exactly: every
by-hand step used one number or "read one named cell", so no matrix product ever happened by hand,
and $W_Q$ looked like "pick a labelled cell". With the equation-first structure (#103) the matrix
version has a natural place at the end of piece 1 and of the whole line.

**Alternatives rejected.** A 2x3 $W_Q$ on new vectors (the reviewer's literal ask): a second toy to
learn; reusing the creature vectors keeps one running example. Replacing the one-number toy: it is
still the clearest way to see "a noun asks, an adjective answers"; the matrix toy follows it. Running
GPT-2's real $W_Q$: not by hand, and the shapes frames already cover the sizes.

**What would change this.** If students in the room lose the thread at the matrix frames, keep the
whole-line frame and the code run, and cut the two piece-1 frames.

---

## #107 - Three more LLM projects join #106's six: an Armenian embedding fine-tune, a 1B model taught to call tools (both on a rented GPU), and an MCP server for the "great sketch show"

**Date:** 2026-10-28 · **Status:** active as a list; the class project is #144, extends #106 (instructor, by phone through a voice bot, picking from a
second list of ten ideas). Written down only; nothing built. **Project 9 dropped 2026-11-24 (#121).**

**Decision.**

7. **Fine-tune an Armenian embedding model** - a small embedding model trained on Armenian question-passage pairs
   with the contrastive loss from L41, compared with off-the-shelf models on recall@k. Feeds #106's textbook RAG.
8. **Teach a 1B model to call tools** - fine-tune a tiny model to emit valid tool calls, compared with prompting a
   big model on accuracy and cost. Links fine-tuning, tool calling and #106's on-prem project.
9. **MCP server for the "great sketch show"** - the instructor's words; the voice bot heard "Garkin Haortum" and the
   instructor spelled "K-A-R-G...", read here as Kargin Haghordum (Կարգին հաղորդում), the Armenian sketch comedy
   show. Instructor: "I'll understand later". Scope (episodes, sketches, quotes, search) not discussed yet.

Projects 7 and 8 include **renting a GPU in the cloud** as a skill in its own right ("how can we rent a GPU from
RunPod, for example"). RunPod is the instructor's example, not a chosen provider; #96's Colab T4 route is the one
already used in this repo.

**Why.** From the job snapshot (`_knowledge/ml_job_market/`): embeddings in 44% and fine-tuning in 55% of worldwide
LLM jobs (by company), MCP already at 8 of 23 Armenian ML employers, tool calling at 32% of worldwide LLM jobs.
Renting a GPU is what fine-tuning takes once a laptop is not enough, which is the case on this course's machines.

**Alternatives not picked (same list).** An Armenian speech-to-text benchmark, a synthetic data factory, a cost
router with a semantic cache, Armenian personal-data redaction, a RAG hallucination checker, a homework auto-grader,
call-center analytics.

**Still open.** Project 9's subject and scope (confirm the reading above). The GPU provider and a spending cap per
student. The base models for 7 and 8, and where the Armenian question-passage pairs and the tool-call training data
come from.

**What would change this.** Project 9's subject read wrongly (rename the entry). GPU rental too costly or too
fiddly for students to do themselves (then the instructor runs the jobs, students get the notebooks).

---

## #106 - The LLM part's student projects: textbook RAG, an Armenian voice prep assistant, a text-to-SQL agent, an Armenian benchmark, a QLoRA translit fixer, and something on-prem

**Date:** 2026-10-28 · **Status:** active as a list; the class project is #144 (instructor, by phone, picking from fifteen ideas offered after the
job-market snapshot). Each project's details are still open (below).

**Decision.** Six portfolio projects, each tied to stream-B sessions (#105):

1. **RAG on a textbook** - questions answered from one textbook, with citations to the section and an eval set (B3 to B5).
2. **Voice AI prep assistant, in Armenian** - a spoken prep assistant over materials the course provides, so students
   can use it themselves too (B7, built on B4 and B6).
3. **SQL analytics agent** - natural-language questions to SQL on a database, read-only, checked by a question set (B2, B6).
4. **A small Armenian benchmark** - Armenian questions with reference answers, an LLM judge checked against human
   labels, several models compared (B5, LLM-11).
5. **QLoRA translit fixer** - fine-tune a small model to turn Latin-typed Armenian into Armenian script, measured by
   character error rate before and after (B10, LLM-13). Tentative: "maybe something else, but perhaps this one".
6. **Something on-prem** - an LLM app on local hardware, compared with a hosted API on quality, latency and cost
   (B9, LLM-12).

**Why.** The 2026-10-28 snapshot (`_knowledge/ml_job_market/`, 74 Armenian ML/AI/DS postings from 23 companies):
by share of companies, LLMs 65%, CI/CD 57%, agents 52%, SQL 48%, RAG 43%, fine-tuning 26% (55% of worldwide LLM
jobs), evals 26% (49%). Only 4 of the 74 are entry level, so the projects have to read as work samples. Each one
carries an Armenian angle (Armenian content, Latin-typed Armenian, Armenian evaluation). Voice is the exception:
speech appears in only 4 Armenian postings; the instructor picked it anyway, as a tool students will use.

**Alternatives not picked (offered the same day).** Bank-support agent with MCP tools, a classic model in production,
an analyst-track project, an LLM skill extractor for job ads, a CV-to-job matcher, multilingual support triage, an
LLM observability dashboard, a PR review bot, a prompt-injection red-team lab. The lecture-companion idea partly lives
on inside project 2 (course materials); the local-vs-API comparison is project 6.

**Still open.** Which textbook. Whether "prep" means exam prep over course materials or interview prep, and the voice
stack (#105's Q7). The database for the SQL agent. Benchmark size and which models. Whether the translit fixer stays.
The on-prem runtime: project 6 meets #74's own trigger ("a practical that has students run a model locally: it then
needs one named runtime"). Model access for all six (#105's Q3; #104 already calls models through OpenRouter).

**What would change this.** Armenian speech-to-text measuring too poor for a usable assistant (then project 2 goes
text-first, voice optional). Too little Latin-typed Armenian data to show a gain (then project 5 is swapped). A later
job snapshot where an unpicked skill (MCP, observability) clearly overtakes a picked one in Armenian ads.

---

## #105 - After LLM-6 the LLM part splits into two alternating streams: A (theory, the built decks) and B (applied workshops)

**Date:** 2026-10-28 · **Status:** active, direction only (instructor: "lgtm" on `llms/TWO_STREAMS_PROPOSAL.html`).
That page's Q1 to Q8 are open and no deck has been moved: each move (LLM-6 up, LLM-10 into B1, LLM-11's judge
frames into B5) waits for its own yes.

**Decision.** A shared trunk (LLM-1, the tokenization practical of #104, LLM-2, LLM-6 moved up from session 6 to 4,
then B0: a first real API call where every LLM-6 knob is a request field), then two streams, one session each:
A keeps the built theory decks LLM-3 to LLM-14 in order; B is a workshop line (prompting, structured outputs and MCP,
search, RAG, evals, agents, voice, local models, QLoRA, capstone) that reuses LLM-10 and L41 to L44 as slides.

**Why.** Instructor: "i dont like that we dont really have much opportunity for practicals that are relevant to
industry". The plan had 17 lectures, two unbuilt practicals, no session where students call a model API, and RAG at
session 12. The split mirrors mlabonne/llm-course's "LLM Scientist" / "LLM Engineer" tracks, and the job snapshot
(#106) backs stream B's content. LLM-6 leans on the attention decks in only three places (lines 118 and 713, one
link label), so moving it is cheap.

**Alternatives rejected.** The single line with two practicals. Stream B as one block after A (no API until the
end). Students choosing one stream (still open as Q1).

**What would change this.** No free practical slot each week (#96 said there was none for the RNN practical): then
stream B gets cut, not squeezed. Moving LLM-6 before attention, if approved, reopens #67's left-to-right order for
that one deck.

---

## #104 - The practical after LLM-1 builds a BPE on Armenian, audits 14 tokenizers, and probes GPT-4o's never-seen Armenian tokens live

**Date:** 2026-10-28 · **Status:** active (instructor: "i like your recommended design", "solution
notebook ran by me", "add new ones", "it will be 02", "u can reexecute its fine").

**Decision.** `llms/01_tokenization/02_armenian_tokens_solution.ipynb`, generated and executed by
`py_src/build_tokenization_practical_nb.py`, instructor-run, no student version. Three parts: a
byte-level BPE from scratch on 100,000 characters of Armenian Wikipedia; 14 public tokenizers from
2018 to 2026 (August's eight plus DeepSeek-V3, Llama 4, Qwen3, gpt-oss, Qwen3.5, Gemma 4) on Armenian;
GPT-4o's never-seen Armenian tokens, probed live on gpt-4o-mini, gpt-4.1-nano and gpt-oss-20b through
OpenRouter (~65 calls, ~$0.001 per run, every call in `results/02_probe_ledger.json`). The Armenian
premium is measured **per meaning**, on the 1,997 parallel sentences of NTREX-128 (English news,
professionally translated), not per character on Wikipedia. Tokenizers are read from `tokenizer.json`
with the `tokenizers` library, not `transformers`. Design and findings: `02_armenian_tokens_OUTLINE.md`.

**Why.** Measured before writing (exploration 2026-10-28): plain-Python BPE does 500 merges on 100,000
characters in ~30 s, so students can watch it train; its first merge is the letter ա rebuilt from two
bytes, and on English it gets 1.02 characters per token - GPT-4's Armenian problem, mirrored. The
per-meaning premium is the fair comparison: Armenian news text is 1.07x the length of the same English,
so GPT-4 costs x9.16 per meaning (x8.57 per character), GPT-4o x1.73 (x1.62). Of the 14 tokenizers only
GPT-4o's (shared by gpt-oss) has Armenian tokens that 20M characters never produce (2: վերաբերյ,
աեւ), and gpt-4o-mini still returns nothing when asked to repeat them, as in August. `import
transformers` 5.15 alone takes ~70 s on this laptop.

**Alternatives rejected.** A student version with stubs (instructor: solution only). Audit and glitch
only, without the build (the instructor chose all three). The per-character premium (it compares
different texts; raised by the "you should know" plugin, and measured: it understates GPT-4's
premium). FLORES-200 as the parallel corpus (gated on Hugging Face; this machine has no token).
Replaying August's saved probe answers instead of live calls (the instructor allowed re-execution, and
the models may have changed since).

**What would change this.** If OpenRouter stops serving one of the three models, swap in another
model on the o200k vocabulary (the `KeyError` in the price cell says which). If a newer tokenizer turns
out to have never-seen Armenian tokens, probe its model too. If the probe stops failing on both
never-seen tokens, the Part 3 prose (written against the 2026-10-28 run) must be rewritten.

---

## #103 - LLM-3 shows the attention equation first and unpacks it piece by piece; the causal mask moves in from LLM-4, with CLM, MLM and padding

**Date:** 2026-10-28 · **Status:** active (instructor: "show the equation earlier and ... go over
unravelling components with time, also make explanation a lot more visual, do more of show not tell
... introduce terms of masked language modeling and the other one, explain better how masking
works"; picked: move the mask frames, milestones + corner strip, a padding frame).

**Decision.** `LLM3_attention.tex` goes from 44 to 64 pages. (1) The equation appears right after
"The fix, in one idea" with its four pieces each labelled by an open question, and comes back on
"Putting it together" with each question answered. (2) Before each piece is unpacked, a plain
**milestone** frame shows the equation with only that piece lit (QK^T, softmax, sqrt(d_k), V; a fifth
"whole line" milestone was cut after the student review as an empty copy of "Putting it together"),
and a small copy with the same piece lit sits in the top-right corner of every titled frame of that
piece (`\setpiece`, a frametitle hook). (3) Text-only mechanics became generated
figures (`attention_figs.py`: three moves, toy chips, dict vs soft lookup, w_Q/w_K on the chips, value
chip arithmetic, GPT-2's c_attn); "why softmax" and "why sqrt(d_k)" split into 2 and 3 frames with
new figures (argmax vs softmax; q.k spread for d_k = 4, 16, 64; saturation steps). (4) A new section
"Masking: who may look at whom" (`masking_figs.py`, 11 figures): two fill-in games, causal language
modeling (CLM), the cheat, the mask in three steps, creature's grid masked, minus infinity before
vs 0 after, one pass = every prefix, masked language modeling (MLM), CLM vs MLM, "two things called
mask", padding. LLM-4 loses its three mask frames (callbacks remain); LLM-5, LLM-6 and LLM-7 point
their mask callbacks at LLM-3; LLM-7 keeps BERT's 80/10/10 recipe and calls it MLM.

**Why.** The equation arrived on page 35 of 44, so students met each piece without knowing what it
was for. The 44-page version told the toy's mechanics in prose (soft dictionary, by-hand frames,
softmax and sqrt(d_k) as dense left columns). No deck named CLM or MLM (LLM-7 taught BERT's
objective unnamed), and masking was split: one aside still in LLM-3, the mechanics in LLM-4. All
new numbers are toy or measured on random draws and asserted in the scripts (e.g. fluffy's unmasked
row puts 82% of its weight on the future; masked 0.33 / 0.67).

**Alternatives rejected.** Keeping LLM-4's mask frames as a recap (duplicate teaching; offered as
Q1, instructor picked "move"). Milestones only, or corner strip only (offered as Q2). Leaving padding
out (GPT-2 pretraining needs none; included because the instructor wanted masking complete). BERT's
80/10/10 in LLM-3 (it is LLM-7's detail). The creature toy as full matrices was not re-offered
(rejected 10-05, 10-20, 10-27).

**What would change this.** If the milestones feel repetitive in the room, they are the piece to
drop (the corner strip carries the same signal). If LLM-5's three-mask
cold open no longer surprises anyone now that LLM-3 draws masks A and B, rework it around mask C.

---

## #102 - The LLM chapter leaves `ml/14_llms` for a root folder `llms/`, one subfolder per deck, and gets its own website part

**Date:** 2026-10-28 · **Status:** active (instructor: "llm parts to become their own folder in root ...
separate section in quarto website", option b: every deck in its own folder; "for now just the
tokenization" on the website).

**Decision.** `ml/14_llms` moved as a pure `git mv` (524 tracked files, history follows) to `llms/`:
`01_tokenization/` ... `14_anatomy_2026/`, each with its deck, outline, `fig/`, `py_src/` and
`results/`; `00_shared/` holds what several decks use (the 30 course-map figures and
`llm_roadmap.py`, the borrowed 3Blue1Brown / paper / Welch Labs stills, `research/`, `sources/`) and an
`archive/` for the July L24-L26 scripts and figures no deck uses (README lists them). Plans stay at
`llms/` top level. Decks now `\input{../../ml/preamble}` and search `../00_shared/fig/`. The website
gets a part "🧠 LLMs" with a new page `llms/01_tokenization/tokenization.qmd`; `attention.qmd` moved
to `llms/03_attention/` and stays in the Machine Learning part for now.

**Why.** The LLM decks are now the next stretch of the course and outgrew one shared chapter folder
(535 files). Scripts needed almost no change: every one finds its folders as `parents[1]` (deck) and
`parents[3]` (repo root), and `llms/NN/py_src/` has the same depth as `ml/14_llms/py_src/`; only
`decoding_figs.py` reads another folder's file (the shared map's results), now by an explicit path.

**Alternatives rejected.** Moving the folder whole (option a) or only tokenization out (c): the
instructor chose one folder per deck. Duplicating shared figures into each deck: 13 course-map
figures are used by two decks each, so they live once in `00_shared/`. Rewriting old paths in
DECISIONS.md, `_learnings/` and `_work_sessions/`: those record where things were; this entry is the
map from old to new (`ml/14_llms/X` -> `llms/<deck>/X`, shared files -> `llms/00_shared/`).

**What would change this.** If a deck needs another deck's figure, move that figure to `00_shared/`
rather than reaching across folders. Old GitHub links to `ml/14_llms/...` PDFs now 404; if students
rely on them, add redirect notes on the chapter page.

---

## #101 - LLM-2 to LLM-5 answer a third student review: corrections and clarifications applied, the big worked examples offered

**Date:** 2026-10-27 · **Status:** active (instructor: "do student review on the 2,3,4,5").

**Decision.** One Sonnet student review per deck (rendered pages only, ~470k tokens in all), every
finding checked against the `.tex` before acting. Applied: real errors and contradictions (LLM-2's
glitch-token "why" clashed with near-perpendicular random rows - now the tied-output mechanism;
LLM-3's wall-1 diagram showed ".8" as an infinity sign, and "the grid is symmetric" was true only of
the scores; LLM-5 said a row "pointing the same way" gets a high score while all logits sit at -80),
missing steps (the induction head's two-layer reason, what causal tracing does, the diffusion LM's
bridge from the cold open, where the 7.6% comes from: a new asserted 3-logit frame), and two frame
moves in LLM-3 (history out of the middle of an argument; "not explanations" after the demo).

**Why.** These were things a student would carry out of the room wrong, or not be able to redo.
Every new number is asserted (head_figs.py `check_shift_toy`; long_context_figs.py
`rope_signed_gap`, since LLM-2's own script needs GPT-2's uncached weights).

**Alternatives rejected.** Cuts of frames the instructor already kept (life maps, Outlines, the
3Blue1Brown stills, the head table). New worked examples that change a deck's design are offered,
not built: the creature toy as real matrices in LLM-3 (asked for the third time), one token through
a whole block in LLM-4, sinusoids by hand in LLM-2, an aligned cross-attention toy in LLM-5.

**What would change this.** If the instructor picks any of the offered examples, build it with an
asserted toy; a fourth review asking for the matrix toy in LLM-3 is a strong signal to build it.

---

## #100 - LLM-5 and LLM-6 gain links, demos and 2023-2026 results (diffusion LMs, self-consistency, the "poem" attack); LLM-5 gets a Sources frame

**Date:** 2026-10-27 · **Status:** active (instructor: "same for llm 6 5").

**Decision.** LLM-5 opens with Hugging Face's three encoder / decoder / encoder-decoder videos,
3Blue1Brown chapter 5 from the unembedding, and bbycroft.net/llm as the live demo; adds "The family,
by name" (ModernBERT, T5's text-to-text prefixes, the Sesame Street names), "Mask A writes after
all" (diffusion language models: LLaDA, Mercury, DiffusionGemma), hybrids in one line pointing to
LLM-14, AlphaFold's Nobel, and a Sources frame. LLM-6 opens with von Platen's "How to generate
text", 3Blue1Brown's temperature segment and two demos (artefact2's llm-sampling, Transformer
Explainer); adds "When a loop breaks" (Nasr et al.'s "poem" divergence attack), "Sample many, then
vote" (self-consistency), Structured Outputs' 100% vs <40%, speculative decoding in production
(Google AI Overviews, Meta's Llama 4), and llama.cpp's defaults re-checked with the GGUF-override
caveat.

**Why.** The same pattern as #97-#99. The diffusion frame answers the cold open's "mask A cannot
write" with its 2025-2026 counterexample, stated as "competitive with", not better. The research
corrected the premises that LLaDA beats LLaMA 3 8B and that Gemini Diffusion shipped.

**Alternatives rejected.** A YouTube video on sampling knobs: none canonical (the candidates were
small or sponsored), so the 3Blue1Brown segment and two hands-on demos instead. A toy majority vote
for self-consistency (the published 56.5% -> 74.4% says it without a new asserted toy).

**What would change this.** If diffusion LMs match autoregressive quality at scale, the LLM-5 frame
grows into a section; if llama.cpp changes its defaults again, the settings frame needs a recheck.

---

## #99 - LLM-3 and LLM-4 gain links, history, cautions and 2022-2025 results; LLM-4 gets an induction-head toy and a Sources frame

**Date:** 2026-10-27 · **Status:** active (instructor: "now similarly work on llm 3 and llm 4").

**Decision.** Both decks open with recommended videos and Transformer Explainer as the live demo
(3Blue1Brown chapters 6 and 7; Karpathy's "Let's build GPT" at the attention and block
timestamps). LLM-3 adds the 2017 paper's story (random author order, the Beatles title, all eight
left Google and one returned, ~279k citations) and "attention weights are not explanations" (Jain
& Wallace vs Wiegreffe & Pinter, flagged as RNN studies). LLM-4 adds an induction-head frame with a
toy in `block_figs.py` (asserted: 0.80 on the copied token), sinks as a 2025 design feature
(Miller's off-by-one, gpt-oss's per-head sink term, Qwen's gated attention), ROME's Eiffel Tower
edit, Golden Gate Claude, SwiGLU's narrower MLP, the logit lens, and a Sources frame. LLM-2 and
LLM-4 now cross-reference attention sinks instead of explaining them twice.

**Why.** The same pattern as #97 and #98: links up front, the real-world results students meet
later, honest limits. The ROME example sits on the project page, not in the paper, and the slide
says so; the venues LLM-4's 2026-10-05 note asked to recheck are all confirmed.

**Alternatives rejected.** Measuring induction heads or a logit lens on GPT-2 (not cached; a
~550 MB download for a teaser that the interpretability chapter covers properly). A numeric X @ W_Q
toy in LLM-3 (rejected by the instructor twice, 10-05 and 10-20).

**What would change this.** If the interpretability chapter ends up teaching induction heads and
Golden Gate Claude in full, trim LLM-4's versions to one-line pointers.

---

## #98 - LLM-2 gains links, a bias frame and "fitting is not using" (lost in the middle, RULER, attention sinks), drawn from published numbers

**Date:** 2026-10-27 · **Status:** active (instructor: "in a similar manner iterate on llm 2").

**Decision.** LLM-2 opens with 3Blue1Brown's chapter 5 (from 12:27) and Jia-Bin Huang's RoPE
video, plus projector.tensorflow.org as the live demo. The embedding half gains Firth's 1957 line
and an honest bias frame (Bolukbasi's "homemaker" next to Nissim et al.'s point that the
no-input-words rule inflates it). The long-context section gains Llama 3.1 and today's ~1M-token
closed models in the table, a predict frame and the lost-in-the-middle U-curve (53.8% in the
middle vs 56.1% with no documents), claimed vs used length (RULER, Context Rot), and attention
sinks tied to GPT-2's slot-0 row (norm 9.88 vs median 3.37, already in `results/`).

**Why.** The long-context section was the thinnest part and is where students meet the topic in
practice (prompts, RAG). The U-curve is plotted by a new `long_context_figs.py` from the paper's
Table 6, because GPT-2's weights are no longer in the HF cache and the slide states a published
result, not a GPT-2 fact (SLIDE_STYLE: measure only real-model claims, no downloads to decorate).

**Alternatives rejected.** Re-downloading GPT-2 (~550 MB) to measure something new: nothing on the
new frames needs it. Efficient NLP's or DeepLearning Hero's RoPE videos (more views; Huang's follows
this deck's order sinusoids -> RoPE -> stretching). YaRN with numbers and sinusoids by hand stay out
(instructor, 2026-10-04).

**What would change this.** If the instructor wants measured long-context behaviour on a real
model, that needs a model download and a GPU run (Colab), not this laptop.

---

## #97 - LLM-1 grows from 44 to 71 pages: two links first, failures before mechanics, Unigram and SentencePiece in full, closed tokenizers; LLM-3 keeps column-vector notation

**Date:** 2026-10-27 · **Status:** active (instructor request; the LLM-3 notation call is mine).

**Decision.** LLM-1 opens with Karpathy's "Let's build the GPT Tokenizer" ("very, very
recommended") and tiktokenizer.vercel.app for a live demo, then Karpathy's list of failures and
three arithmetic frames (GPT-2's number splits, the comma prediction with Singh & Strouse's 84.4% ->
98.9% for GPT-4, why commas help by hand) before the Outline. Unigram and SentencePiece go from 2
frames to 9 (probabilities by hand on T5's real log-probs, Viterbi n-best, the pruning loop, a
Unigram trained on ch11's surnames, a training snippet, subword regularization, the library, T5's
missing byte fallback). Section 5 gains reverse-a-word, JSON vs YAML, the trailing space, glitch
origins, "fixed in GPT-4? mostly", the longest tokens and GPT-4o's lottery tokens; a new section 6
covers whose tokenizer you can see and reverse engineering. LLM-3 keeps `q = W_Q e` and states the
shapes: W_Q is 64 x 768 on the slides, stored transposed (768 x 64) in GPT-2's file and in code.

**Why.** The instructor asked for the links, failures up front ("math stuff"), a longer Unigram /
SentencePiece part, funny tokens and closed tokenizers. The premise "OpenAI and Anthropic don't
publish tokenizers now" was checked and is half true: tiktoken maps every OpenAI model through
GPT-5 to `o200k_base` (GPT-5 by prefix fallback), only chat formatting is unpublished; Anthropic
publishes nothing since Claude 3; Gemini's tokenizer ships as Gemma 3's. The slide says that. For
LLM-3, the query and value frames show 3Blue1Brown stills that draw W_Q times E (column vectors);
row-vector formulas would contradict the pictures.

**Alternatives rejected.** Row-vector notation in LLM-3 (my first proposal: matches code, but not
the stills); keeping failures only in section 5 (the instructor wanted them at the start, so the
opening previews and section 5 explains); SentencePiece's own `sample_encode` for the
subword-regularization figure (it ignores its seed; `_learnings/2026-10-27-1412_...`), replaced by
enumerating all 267 splits and sampling P^0.1 with seed 509.

**What would change this.** If the 10-27 student review finds the front-loaded failure tour
front-runs explanations students cannot follow yet, move the arithmetic by-hand frame into section
5. If the 3Blue1Brown stills in LLM-3 are ever replaced with our own figures, switch to the row form
the code uses.

---

## #96 - The RNN practical is removed; the chapter gets one detailed seq2seq homework project instead

**Date:** 2026-10-24 · **Status:** active, revisited 2026-10-24 (budget moved to a Colab T4 after
measuring; see "Revision" below). Supersedes #40.

**Decision.** `ml/13_rnns/xx_rnn_memory{,_solution}.ipynb` are deleted and their builders moved to
`py_src/archive/`. The chapter's only hands-on material becomes one homework project: an
encoder-decoder (delayed seq2seq, [53]'s 4th taxonomy picture) on two Armenian tasks. Task A: a
date written in words in, the date in digits out, which forces the output to reorder the input
(the alignment grid of [54]). Task B: text with its spaces removed in, the same text with spaces
out, so the decoder has to rebuild the whole sentence from one vector C ([54]'s bottleneck, and
its "so just make C bigger?" question, measured). A per-letter tagger (synced, bidirectional) runs
on Task B's data as the comparison: no single C, so no wall (instructor, same day: "add the per
letter tagger as well"). It has to be explained in more detail than the
usual practicals, since there is no class session for it. Budget: about 10 minutes on a laptop
CPU, no Colab. Data: Armenian text from the web; the date pairs are generated by merging pieces.

**Why.** The instructor has no session left for a practical, so the project is all the students
get. The old practical's Part 4 depended on next-letter prediction, which #95 cut from [54]. The
instructor asked for delayed seq2seq, not synced tagging. The decoder's write-and-feed-back loop is
fine to use: students met it in the ch11 name-inventor project.

**Alternatives rejected.** Keeping Parts 1-3 next to the project (no time for both). The word
splitter as a synced tagger *instead of* seq2seq (the instructor wants delayed seq2seq; the
tagger stays as the comparison). A
bracket-counting task, an authorship classifier and a stroke-sequence classifier (offered, not
picked). Numbers only for Task A (dates chosen for the reordering). `num2words` to generate the
pairs: version 0.5.14 (PyPI, checked 2026-10-24) supports 56 languages, not Armenian ("am" is
Amharic). Colab (10 CPU minutes is enough).

**What would change this.** If, within the CPU budget, accuracy does not fall with input length
on Task B, the bottleneck story needs longer inputs or a smaller C before any prose is written.
If a practical session appears, Parts 1-3 come back from `git show a001201:ml/13_rnns/`.

**Revision (same day, on measured evidence).** The laptop-CPU budget did not survive measurement:
Task B at 10-80 letters, C = 128, 600 steps took 1,119 s and learned nothing (CER ~0.88 at every
length); the same model trains in ~12 s per 1,500 steps on a Colab T4. On the instructor's "run it
on Colab", probes ran there (`colab` CLI in WSL). The project now targets a **Colab T4 runtime,
about 8 minutes**, and the solution notebook is executed on Colab so every cell has output. Task B
uses **5-60 letters with the encoder input reversed** (Sutskever et al., 2014; C = 128, 1,500 steps:
CER 0.06-0.55 reversed vs 0.35-0.71 not). The wall is not under-training: C = 256 at 1,500 / 3,000
/ 12,000 steps gives 0.46 / 0.38 / 0.32 on the longest 5-30 bucket, and at 12,000 steps C = 64 /
128 / 256 reach 0.63 / 0.47 / 0.32 there, while the tagger stays at 0.01-0.02 at every length up to
65 letters. Numbers and runs: `ml/13_rnns/seq2seq_dates_and_spaces_OUTLINE.md`, "Measured".

---

## #95 - [54] drops its language-modeling section and gains two LSTM frames: why c~ and sigmoid, and what is learned

**Date:** 2026-10-23 · **Status:** active (instructor request, after delivering [53]).

**Decision.** The six-frame "Language modeling" section of `ml/13_rnns/54_road_to_attention.tex`
(the objective, the GRU's next-letter bars, the sample / feed back / repeat loop, the surname demo,
the loss curve) is removed: the instructor teaches next-token prediction and the generation loop
later, in the LLM chapter ("i will do that later anyway"). Two frames join the LSTM section. "Why a
candidate c~, and why sigmoid?" shows c~ as [53]'s RNN step used as a proposal, sigmoid gates as
fractions, and tanh as content with a sign. "What is learned, what is computed" is a one-slot toy
cell on the pomegranate sentence: 9 made-up weights (W = [2, -2], W_i = [5, 5], b_i = -3, b_f = 3)
learned, while i, c~ and c are recomputed per word (c = 0.85, 0.81, 1.62; "rotten" instead of
"sweet" gives -0.08, from a throwaway script). The Outline frame gets the Kargin Haghordum still
the instructor picked.

**Why.** The instructor found the deck's answer to "why c~, why sigmoid" unclear and asked for an
example that separates the learned weights from the per-step values.

**Alternatives rejected.** Cutting only the generation-loop frame (the request was the section).
A new sigmoid/tanh curve figure on the c~ frame: the two callout boxes carry the point, and [53]'s
`activation_zoo.pdf` already shows the curves.

**Knock-on edits.** LLM-6's "[54]: generate one token, feed it back, repeat" is reworded to stand
alone. The practical's Task 4.2 no longer cites "[54]'s generation loop". [53] drops "([54] returns
to it)" after the Karpathy diagram credit. `rnn.qmd` describes the new [54]. `surname_*.pdf` and
`py_src/surname_gru.py` stay.

**What would change this.** If the LLM chapter wants the small, fully measured surname GRU as a
warm-up for next-token prediction, the frames come back from
`git show a001201:ml/13_rnns/L21_road_to_attention.tex`, into the LLM deck rather than [54].

---

## #94 - LLM-4 to LLM-6 answer a second student review: the general proofs behind the worked examples

**Date:** 2026-10-20 · **Status:** active (instructor picked 9 of 11 offered fixes). Extends #93.

**Decision.** Second Sonnet student review of each deck (rendered pages only). LLM-4: the
multi-head total (4 x 768^2 + 3,072 biases = 2,362,368) and what 12 heads buy over one wide head;
the residual stream unrolled as x_L = x_0 + u_1 + ... + u_L. LLM-5: why only the last position
predicts (training vs generating); softmax(z + c) = softmax(z) in one line; the decoder block's
three sublayers; BERT's objective, the 128k-token score grid (16.4 billion numbers), the tying
callback, the ViT claim cited. LLM-6: two new frames, "Why it works for any two models" (the
speculative-sampling identity in general) and "By hand: all four knobs, in order"; temperature as
a power, beam's log scores, the penalty tied back to the opening loop.

**Why.** The three reviews converged on one pattern: each deck checks a claim on one worked
example and stops, and the reviewer could repeat the example but not the general reason (LLM-6:
"I checked three tokens, not the identity"). The general lines are short for students with linear
algebra and probability. Every finding was checked against the `.tex`; every new number is asserted
in the deck's figure script (`block_figs.py`, `head_figs.py`, `decoding_figs.py`); the two paper
claims were checked on the full text (Vaswani et al. 2017 3.1 and 3.2.3; Dosovitskiy et al. 2021).

**Alternatives rejected.** A causal-tracing frame and running causal tracing on the cached GPT-2
(offered, not picked; the reviewer's sharpest LLM-4 point, that the cold open shows facts live in
the weights but not that they live in the MLP, stays open); repeats of earlier rejections (the
3Blue1Brown stills in LLM-4 and LLM-5, the life maps, LLM-4's head table / recipe / superposition
aside, a self-reinforcement mechanism slide and cutting the min-p critique in LLM-6).

**What would change this.** If students still accept "facts live in the MLP" on authority, the
causal-tracing run on our own GPT-2 is the next step.

---

## #93 - LLM-1 to LLM-3 answer a second student review; two 3Blue1Brown stills in LLM-3 are replaced

**Date:** 2026-10-20 · **Status:** active (instructor picked every offered fix from a verified list).
Partly revisits the July 2026 choice of "a lot more frames, full size" 3Blue1Brown stills in the
attention deck (recorded in LLM3's provenance), and the 2026-10-05 review that kept them.

**Decision.** Second Sonnet student review of each deck (rendered pages only; all three had one in
early October). LLM-1: the strawberry payoff explains why the letters never reach the model and why
spelling out splits the job; spelling leaks in only through other cuts of the word (`st+raw+berry`,
` STR+AW+B+ERRY`, measured; Kaushal & Mahowald, NAACL 2022), not "only from spelled-out text" as my
first draft said; Unigram shows its probabilities (27 uses, P(low) = 7/27, "low" costs 6.75).
LLM-2: the sinusoid contradiction is resolved (the identity holds for bare waves, the score mixes
token and wave after two learned matrices); RoPE gets its matrix line q^T R_(n-m) k and the sum over
64 pairs; new frame "By hand: four numbers, two speeds" (90 and 30 degrees per slot: the fast pair
alone confuses gap 4 with gap 0). LLM-3: how a translation score is computed and that wall 1 is
cross-attention; softmax saturation in numbers (a +1 nudge moves a losing weight 0.0006 at (8,0,0),
0.21 at (1,0,0)); the key still is now `fs_key.jpg` (the old grab was mid-animation, labels
overlapping) and "why softmax" uses our own `att_softmax_why.pdf` (scores, divided by their sum,
softmax) instead of an unreadable 3D grid; the captioning image is cropped above its cut-off caption.

**Why.** Every finding was checked against the `.tex` first; one was false (LLM-2's "LM head" is not
on the slide) and was dropped. Both LLM-3 reviewers (10-05 and today) found the same stills hard to
read; I checked the two replaced ones on the 150-dpi renders. Every new number is asserted in the
deck's figure script (`tokenization_figs.py`, `embeddings_position_figs.py`, `attention_figs.py`).

**Alternatives rejected.** Cuts that repeat earlier rejections (life-of-a-model maps, WordPiece and
Unigram, the neighbour / glitch / analogy / tying / ALiBi / table frames in LLM-2, the mystery still
and masking aside in LLM-3); a two-number W_Q toy and a numeric X @ W_Q toy (the instructor chose the
one-number toy on 10-05); replacing all 3Blue1Brown stills (only the two broken ones were offered).

**What would change this.** If students still cannot compute Q, K, V from X after LLM-3, the
rejected numeric X @ W_Q toy is the next step; a third review flagging the remaining stills would
argue for redrawing them.

---

## #92 - The RNN decks answer their student review: a 2x2 eigenvalue bridge in L20, one full LSTM step in numbers in L21, and the smaller fixes it asked for

**Date:** 2026-10-20 · **Status:** active (instructor picked from a verified finding list).
Extends #84.

**Decision.** After a Sonnet student review of each deck (rendered pages only), L20 gains "From one
number to a matrix" (V = [[1, -0.2], [-0.2, 1]], eigenvalues 0.8 / 1.2; (1, 0) multiplied 29 times
grows to 139.9x) between the scalar 0.8^29 frame and the derivation, and L21 gains "One full LSTM
step, in numbers" (keep [1.8, -0.1] + write [0.10, 0.72] = c [1.90, 0.62]; z = [0.91, 0.03], slot 2
holds 0.62 but shows 0.03). Smaller fixes: the derivation argues the D's as a bound (tanh' <= 1)
instead of "set them to the identity"; the dL/dV sum, the log-loss and truncated BPTT are written
down; the mask copies the state "as if the pad was never read"; the vanishing frame uses the Goris
sentence and z (it used "The cat ... was" and h); L21 names softmax, sigma(0) = 0.5 vs sigma(3) =
0.95, the ignored gate paths, 0.97^100 vs 0.99^100 vs 0.8^100, why the forget gate came in 2000
(Gers et al.: the cell state grew until the network broke down), C = the encoder's last state fed
to every step (Cho et al.), and which next-chapter move takes down which wall.

**Why.** Both reviewers followed the mechanics and lost the thread at the "why it works" step: the
L20 reviewer at "set the D's to the identity" (my own wording from #84), the L21 reviewer at
"ignore the paths through the gates". Every finding was checked against the source before it was
offered; arithmetic in both new frames is computed, not typed (figure assertions in
`l20_diagrams.py`, a throwaway script for the LSTM step).

**Alternatives rejected.** Reviewer cuts that undo instructor decisions (the four equations, the
history timelines, the surname click-throughs, the tanh / one-hot / bidirectional / summary frames);
a numbered backward pass for the toy net (offered, not picked: depth beyond a quick lecture); a
seq2seq "patches" line (offered, not picked).

**What would change this.** If students in the room still stall on the derivation after the 2x2
frame, the next step is the numbered backward pass that was offered and not built.

---

## #91 - ch19 decks 01-02 polish: layers are "after layer L" counted from 0 on every axis, the attention strip becomes two frames, deck 3's puzzle stays hidden

**Date:** 2026-10-17 · **Status:** active (made autonomously on the instructor's "improve the first
2 chapters", to be reviewed)

**Decision.** (1) Every layer axis in ch19 reads "emb, 0, 1, ..., 11" = the residual stream
*after* layer L, layers counted from 0 like the head names (L9H9); `mi_common.stream_ticks()`
converts TransformerLens's `accumulated_resid` labels and raises on anything unexpected. (2) In
`02_opening_the_box`, the four-head attention strip becomes two frames: one full pattern (L9H9,
how to read a heatmap) and the last row of all four heads, with L10H7's direct logit attribution
on the same sentence as the "same picture, opposite effect" example. (3) L9H8's measured
attribution (+0.10) stays off deck 2's slides. (4) `01_mech_interp_intro` gains a by-hand bridge
frame, "A neuron is a direction too". (5) Every figure in both decks is drawn at its slot size.

**Why.** (1) The raw labels caused a real error: the Apple logit-lens frame read "first after
layer 9" off a bar that is the stream after layer 8 (`l45_easy_figs.json`: rank 22 at `8_pre`,
first at `9_pre`), so the slide claimed the fact arrives in the same layer as the IOI answer when
it arrives one layer earlier. (2) The strip rendered at 2.7 pt and had no caption saying what to
look at; it also came *after* a frame that called it "the four on the last slide". Measured on
the running sentence: L9H9 93% on " William", DLA +3.81; L10H7 92%, DLA -2.59. (3) Deck 3's cold
open asks which of L9H9/L9H6/L9H8 does nothing; printing L9H8's number in deck 2 would answer it
a lecture early. (4) The intro went from "each neuron is one feature" (the toy) straight to "a
feature is a direction" (GPT-2) without saying that a neuron is the special case of a direction.
(5) `detect_small_figure_text.py` (added 2026-10-01, after these decks were built) flagged 10
pages at 2.7-5.3 pt; after the redraw both decks report 0.

**Alternatives rejected.** *1-based "layers passed through" axes* (what `l45_lens_fact.pdf`
used) - clashes with the head names every later deck uses. *Keep the four full patterns and just
enlarge them* - 16 token labels per panel cannot reach 5.5 pt with four panels across a slide.
*Use L9H8 as the opposite-effect example* - spoils deck 3. *Re-run GPT-2 for every redraw* -
`l45_figs.py`, `l45_extra_figs.py` and `l45_residual_stream.py` gained `--plot-only`; the one
re-measurement needed (attention patterns, the 12x12 induction matrix and per-head attribution
were not saved before) reproduced every saved number to 0.0.

**What would change this.** If the instructor prefers 1-based layer counting on slides, change
`stream_ticks()` and the head-name convention together, never one alone. If a student review
finds the two-frame attention section slower than the old single strip, merge them back at a
readable size.

---

## #90 - The ch19 mech-interp decks are numbered `01_`-`08_`, the four core decks first, before delivery

**Date:** 2026-10-17 · **Status:** active (instructor) · **Supersedes #37**

**Decision.** The eight `xx_` decks in `ml/ch19_mech_interp/` get a chapter-local number, core
decks first and the optional add-ons after them: `01_mech_interp_intro`, `02_opening_the_box`,
`03_does_it_actually_do_that`, `04_features` (core), `05_vision_circuits`,
`06_transformer_circuits`, `07_where_facts_live`, `08_personas_and_diffing` (add-ons)
(`.tex` + `.pdf`, `git mv`). The `mech_interp.qmd` list, the intro deck's plan table and the
decks' "Next" boxes follow this order.

**Why.** Instructor's ask (2026-10-17): replace `xx_` with 01, 02, ... in a logical order, then
"lets do all core then add ons". The first rename the same day used the interleaved order of the
`EXTENSION_PLAN.md` table (each add-on right after the core deck it builds on); the instructor
switched it to core-first. Core-first keeps the core path gap-free (01-04) when add-ons are
dropped, and every add-on still has all its prerequisites before it. The cost: the add-ons'
"Next" boxes and forward references to core decks ("the features lecture asks...") had to be
reworded, since under core-first those core lectures come earlier.

**Alternatives rejected.** *Interleaved (1, add-on, 2, add-on, ...)* - the first version of this
entry; replaced by the instructor. *Keep `xx_` until delivery (#37)* - overruled by the instructor.

**What would change this.** `01_`-`08_` are chapter numbers, while `NN_` elsewhere in `ml/` is the
course-wide lecture number (`ml/01_regression_intro/02_linear_regression_derivations.tex` is
lecture 2). When a ch19 deck is delivered and gets a slot in `ml/00_plan.md`, decide whether it
takes its delivery number per `CONVENTIONS.md` or keeps the chapter number.

---

## #89 - The per-chapter Google Form quizzes are dropped

**Date:** 2026-10-17 · **Status:** active (instructor: "we wont be doing google forms anymore";
then "remove the form from others as well").

**Decision.** No new "📝 Թեմայի վերաբերյալ հարցաշար (Google Form)" quizzes. The same day the
line came off `ml/12_cnn/12_cnn.qmd` and then the 12 other chapter pages that only ever showed
"TBD". It also came out of the CONVENTIONS QMD template (with the `gform/` folder) and the
WORKFLOWS row. `01_regression_intro` keeps its one real form and `gform/` folder.

**Why.** The instructor's call. Of 14 ML chapter pages, only `01_regression_intro` ever got a
real form. The other 13 have shown "TBD" since they were made, so the line promised something
that never came.

**Alternatives rejected.** *Keep the "TBD" lines*: they promise a quiz that will not come.
*Remove `01_regression_intro`'s real form too*: students used it. It stays unless the
instructor says otherwise.

**What would change this.** If quizzes come back in another form (Moodle, in-class), add a new
line to the template rather than reviving the Google Form one.

---

## #88 - CNN chapter wrap-up: planning files deleted, non-lecture notebooks renamed `extra_*`, Gesture Snake folder numbered, traffic light committed without its data

**Date:** 2026-10-17 · **Status:** active (instructor: "lets wrap up this cnn chapter", then picked
each of the choices below from presented options).

**Decision.** In `ml/12_cnn/`:

- **Deleted:** the four `NN_*_OUTLINE.md`, `48_cnn_foundations_QUESTIONS.md`, `49/50/51_DECISIONS.md`,
  `HW1b_photoshop_PLAN.md`, and `HW1c_biopsy.ipynb` + `HW1c_biopsy_solution.ipynb` (retired by #61,
  unlinked since). All recoverable with `git show 1a62099:ml/12_cnn/<file>`. The decks' build-note
  comments and `CNN_CHAPTER_PLAN.md` now say so.
- **Kept:** `CNN_CHAPTER_PLAN.md`, because `ml/13_rnns/RNN_CHAPTER_PLAN.md` follows it as its playbook.
- **Renamed:** `HW1b_photoshop_solution.ipynb` -> `extra_photoshop_solution.ipynb`,
  `liver_biopsy_solution.ipynb` -> `extra_liver_biopsy_solution.ipynb`, `project_barcode.ipynb` ->
  `extra_barcode.ipynb`, `gesture_snake/` -> `52_gesture_snake/`, `traffic_light/` ->
  `extra_traffic_light/`. The `extra_` prefix marks material that has no playlist video. The text inside
  still says "HW1b".
- **Traffic light:** committed without `data/` (504 files, 3.1 MB, git-ignored). Its README says how
  the data was made and that only the instructor's copy has the camera crops. It stays off the chapter
  page (#61).
- **Chapter page:** gets the [48]-[51] video links.

**Why.** The planning files did their job before delivery, and #83 already renumbered the chapter to
the playlist. The `extra_` names leave the numbered files as the ones with a video. The traffic-light
camera crops come from YouTube live streams captured on 2026-09-07. They cannot be re-downloaded, so
keeping them out of the public repo is a one-way choice. The README says that instead of implying
the data can be rebuilt.

**Alternatives rejected.** *`extra_HW1b_photoshop_solution.ipynb` (prefix only)*: it would keep the
name the text uses, but the instructor chose the shorter names. *Deleting `CNN_CHAPTER_PLAN.md`*: it
would break the RNN plan's two pointers to it. *Linking the traffic light from the page*: students
cannot get its data, and its text cites the deleted HW1c. *Committing the traffic-light data*: the
instructor said no.

**What would change this.** If the traffic light becomes a real practical, ship its data with it, for
example as a zip, and fix the HW1c mentions. If a playlist video is made for an `extra_` notebook,
give it the video's number.

---

## #87 - Gesture Snake gains Part 8b: fine-tune only ResNet-18's last conv layer, from the probe (LP-FT) and from a random head

**Date:** 2026-10-16 · **Status:** active (instructor: "add a section on finetuning, like only the
last conv layer"; "LP-FT + random head" picked from three presented scopes).

**Decision.** New Part 8b unfreezes `layer4[1].conv2` (2,359,296 weights, 21% of the trunk) of a
**copy** of Part 8's trunk and trains it with the shared `train()` loop at lr 1e-3, 10 epochs, no
augmentation. Run 1 starts the head from Part 8's logistic regression (LP-FT, [50]'s recipe). Run
2 starts it random. Same layer, learning rate and batches. `FineTuned.train()` sends the trunk back to
eval mode so frozen BatchNorm keeps ImageNet's statistics. The notebook checks this by asserting
that every other `state_dict` entry is unchanged. Part 10 scores both on strangers. Part 11 exports
only the LP-FT model (`gesture_model_finetuned.pt2`). By #85's best-validation rule it becomes
`gesture_model.pt2`. The full run grows from 561 s to 753 s.

**Why.** Measured in four scratch runs (deterministic; the notebook reproduced them exactly):

| last conv fine-tuned, head from | lr | val, last (best) | strangers | conv weights moved |
|---|---|---|---|---|
| (frozen probe, Part 8) | - | 64.0% | 44.4% | 0 |
| probe | 1e-4 | 68.0% (72.0%) | - | - |
| probe, + augmentation | 1e-4 | 67.6% (72.0%) | 42.2% | 9.3% |
| **probe (LP-FT)** | 1e-3 | **76.0%** (78.0%) | **42.2%** | 34.8% |
| **random** | 1e-3 | **82.8%** (84.4%) | **35.6%** | 44.5% |

At 1e-4 the conv layer moved 9.3% (augmented run) and the gain stayed within the 5-burst noise. At 1e-3 the
random-head run wins on the student's own validation bursts but drops almost to the "always
nothing" baseline (33.3%) on strangers. That is the pattern on [50]'s LP-FT slide (Kumar et al.,
ICLR 2022), reproduced on the class's own data, so the notebook shows both runs. It is 6 photos
of 90, and the prose says it is a hint, not proof. LP-FT's first epoch drops training accuracy from
100.0% to 67.2%: Adam's steps are about lr in size however small the gradient is.

**Alternatives rejected.** LP-FT only (+2.5 min instead of +5): the LP-FT rule would only be
stated, not shown. Random head only: the tutorial default, and the deck's rule would be contradicted
without explanation. lr 1e-4 ("small", per the deck): 68.0% after 10 epochs, a gain the jumpy
validation (48.4% to 72.0% along the way) cannot tell from noise. Augmentation during fine-tuning: no gain at 1e-4 (67.6% against 68.0%). Caching activations
below the unfrozen layer to save time: faster, but the residual block needs two cached tensors and
the shared `train()` loop could not be reused. Exporting the random-head model: it would win #85's
rule at 82.8% while scoring 35.6% on strangers.

**What would change this.** If more bursts per class are recorded and the random head no longer
loses on strangers, drop the "flips" framing in Part 10. If a 13-minute notebook is too long for
class, cut run 2 and keep its numbers in this entry. If the game feels slow with the ResNet default
(59.6 ms per frame), change #85's rule to include latency.

---

## #86 - Gesture Snake trains without augmentation first, adds an error-analysis part, moves augmentation into a later experiment, and adds CLIP

**Date:** 2026-10-16 · **Status:** active (instructor: "remove the augmentation part", then "show it
as an experiment"; "do error analysis... I deliberately put issues there"; CLIP library and
zero-shot picked from presented options).

**Decision.** The practical now has 11 parts. Every network in Part 3 trains **without**
augmentation (`train(..., augment=None)`). New Part 4 (error analysis) shows each training burst
next to its validation burst, with 50-frame averages that make the static background visible, and
then two checks: logistic regression on 3 colour numbers per region, and each validation crop's
nearest training crop in pixels. The old Part 3 (the label-changing flip) moved into new Part 6,
which retrains the bigger CNN with augmentation. New Part 9 uses CLIP through `transformers`
(`openai/clip-vit-base-patch32`): a linear probe on the 512-number image embeddings, plus zero-shot
with one editable sentence per class. Part 10 (strangers) now shows the photos, adds an "always
nothing" baseline, and scores every model. The ResNet-18 probe no longer trains on mirrored copies.
`requirements.txt` gains `transformers==5.15.0`, `huggingface-hub==1.27.0`, `tokenizers==0.22.1`
and `safetensors==0.8.0`, which are the versions in `ma`.

**Why.** Measured on the instructor's 500 crops (2 threads, full run 561 s):

| | val, last epoch | strangers |
|---|---|---|
| plain ANN / small CNN / bigger CNN, no augmentation | 49.6% / 46.0% / 42.0% | 23.3% / 17.8% / 21.1% |
| bigger CNN + augmentation | 66.0% (best 90.0%) | 17.8% |
| ResNet-18 probe (no mirrors) | 64.0% | 44.4% |
| CLIP probe / CLIP zero-shot | 47.6% / 27.6% | 43.3% / 41.1% |

Without augmentation, all three networks fail on the same classes ("up" right 0, 0 and 1 times out
of 50), which is what motivates the error analysis. The planted shortcuts are measurable: 3 numbers
of bottom-left-corner colour name the training class 94.4% of the time and score 22.0% on
validation. In pixel space the nearest training crop is "nothing" for 45 of 50 validation "up" and
50 of 50 "left" crops, the same pattern as the small CNN's confusion matrix. The small CNN's
Grad-CAM sits on the radiator. The "flip changes the label" lesson survives in Part 6.
`50_transfer_learning.tex:866` removed a slide because the practical covered it.

**Alternatives rejected.** Removing augmentation everywhere: the instructor first chose this,
then switched after seeing the bigger CNN drop from 66.0% to 42.0%. Silent augmentation inside
`train()` was the other option offered. For CLIP: `open_clip_torch` 3.3.0 (same 605 MB weights, a
new install), an optional/skippable CLIP cell, and MobileCLIP2-S0 (300 MB but its own `mobileclip`
package, 440 downloads). `transformers` was already in `ma`.

**What would change this.** If students without bandwidth cannot get the 605 MB weights, make the
CLIP cells skippable. If a third burst is recorded, early stopping becomes honest and the
"lucky epoch" caveats can go. If CLIP's left/right failure turns out to be a prompt problem
(different wording fixes it), say so in Part 9.

---

## #85 - Gesture Snake trains a plain ANN and a bigger CNN next to the small CNN; the default model goes to whichever wins

**Date:** 2026-10-16 · **Status:** superseded in part by #86 (training is unaugmented by default;
augmentation is Part 6's experiment). The ANN, bigger CNN and export rule still stand. (Instructor
request: "add a bigger CNN, this one sucks, but don't remove it", plus a plain-ANN comparison.)

**Decision.** `52_gesture_snake_solution.ipynb` gains Part 4b (a plain ANN, 3,179,525 weights) and
Part 4c (`bigger_cnn()`: five conv blocks 16-32-64-128-256, a hidden dense layer of 128, dropout 0.5,
525,445 weights). All three use the same `train()`: lr 2e-3, 20 epochs, one shared batch order
(seeded per call). After every epoch, `train()` evaluates both sets without augmentation and prints
loss and accuracy for each. The curves plot loss next to loss and accuracy next to accuracy, instead
of training loss and validation accuracy on twin axes. The export rule is unchanged (the highest
validation accuracy among small CNN, bigger CNN and ResNet-18 probe becomes `gesture_model.pt2`), so on
the instructor's recordings the default is now the bigger CNN, not the ResNet probe. "Part 4b"
used to name the GAP-head experiment of #57, which was cut on 2026-10-01; the name is reused.

**Why.** Measured on the instructor's 500 crops (train burst 1, validate burst 2, 2 CPU threads):

| model | val acc, last epoch | best (epoch) | strangers | ms/frame |
|---|---|---|---|---|
| plain ANN | 50.8% | 54.4% (9) | 25.6% | 1.6 |
| small CNN | 59.6% | 64.8% (14) | 24.4% | 3.5 |
| bigger CNN | 66.0% | 90.0% (9) | 17.8% | 8.3 |
| ResNet-18 probe | 64.4% | - | 34.4% | 54.7 |

The channels grow only where the maps are already small, so the bigger CNN costs 64 s to train,
against the small CNN's 76 s in the same run. Its last conv layer sees 156 px against the small
CNN's 36 px (the `receptive_fields()` printout). Full notebook run: 335 s (was 157 s).

**Alternatives rejected.** A VGG-style net (two convs per block, 32-256 channels at full
resolution): about 22x the small CNN's multiply-adds, so an estimated hour of training on 2 threads.
It was never run - the probe was stopped before it got there. Giving the plain ANN half the learning rate: 1e-3 gave 48.8% and
2e-3 gave 50.8%, so there was no reason to treat it differently. Making the ResNet probe the default
regardless of score: the rule stays simple, and the notebook's last note says to try
`--model gesture_model_resnet.pt2` instead.

**What would change this.** If the bigger CNN plays worse than the ResNet probe live (it is jumpy:
31.6% to 90.0% between epochs, and 17.8% on strangers), make the probe the default. A third
recorded burst would give an honest early-stopping split and settle which model is better.

---

## #84 - The RNN decks' core diagrams move from TikZ to slot-sized matplotlib; L20 gains pad + mask and folded vs unrolled, L21 a gate story

**Date:** 2026-10-15 · **Status:** active (instructor, two rounds of multiple-choice review).

**Decision.** Every broken or undersized TikZ diagram in L20/L21 is redrawn in
`ml/13_rnns/py_src/l20_diagrams.py` / `l21_diagrams.py` at the width it gets on the slide. New
frames: L20 "Unrolling: one loop, drawn out in time" (the old "Unrolling" click-through was an
order test and is retitled "Same words, different order"), "Predict-first: are pads harmless?"
and "The fix: pad, then mask"; L21 "A gate is a soft switch" (the predict-first gate example, moved
out of the anatomy frame) and "Watching one memory slot" (a 5-click gate story on L20's Goris
sentence, illustrative gates, computed cell). The sequence zoo swaps time series for speech and
music. Corrections: the BPTT chain is written interleaved (`D V^T D V^T ...`), the measured
frame's "coin flip" and "succeeds" become per-seed numbers, and `nn.LSTM`'s 1,216 parameters are
noted next to the 1,152 by hand.

**Why.** The rendered review found overlapping boxes ("What vanishing means in practice", the four
equations, the bottleneck), a wire tangle (LSTM anatomy), a thumbnail with no words in it (the
Alammar seq2seq still) and all-to-all dashed arrows merged into a smear (cliffhanger); most other
TikZ diagrams filled half their slot. The instructor's goal for the chapter: text-processing
practice students need later, LSTM intuition without a deep dive, and the road to attention. Pad +
mask was the "needed later" pick: the toy net's score moves 0.38 -> 0.65 after one zero pad
(computed and asserted in `l20_diagrams.py`), and the same mask returns as `attention_mask` in the
LLM chapter. After the change both decks pass all three detectors (0 pages under 5.5 pt, 0 footer
collisions, 0 clipped apart from the known `[fragile]` false positive).

**Alternatives rejected.** Fixing the TikZ in place (smaller diff, but TikZ layout produced the
problems, and `SLIDE_STYLE.md` wants essential figures in Python); borrowing canonical images
everywhere (prettier quickly, but the running example is lost). Offered and not picked by the
instructor: a PyTorch pipeline-and-shapes frame, teacher forcing, stacked RNNs, Karpathy's
interpretable-neuron images, a GRU-vs-LSTM diagram, and a stock-price frame ("time series was a
bad example").

**What would change this.** If the instructor wants the shapes walkthrough or teacher forcing after
delivering the lectures, add them to the decks. If students read the illustrative gate story as a
measurement, replace its gate values with ones read from a trained LSTM.

---

## #83 - The CNN chapter's numbers follow the playlist: [49] architectures, [50] transfer learning, [51] vision tasks, [52] Gesture Snake

**Date:** 2026-10-15 · **Status:** active (instructor, after delivering transfer learning and
vision tasks on 2026-10-14: "i havent done practicals in between so last 2 are 50 and 51"; the
biopsy name picked from three options).

**Decision.** The decks after [48] move down one number: `50_cnn_architectures` -> `49_`,
`51_transfer_learning` -> `50_`, `52_vision_tasks` -> `51_` (with their `_DECISIONS.md`,
`_OUTLINE.md` and notes PDFs), and the practical `53_gesture_snake_solution.ipynb` -> `52_`.
Slide labels follow ([50] -> [49], [51] -> [50], [52] -> [51]) in the four CNN decks, the
conv-math appendix, L20, L21, LLM-4, the chapter page, the figure scripts' docstrings, the
chapter-arc badges, and the markdown cells of four notebooks and their builders. The liver
biopsy notebook, which held 49 while it was planned as the practical after [48], drops its
number: `liver_biopsy_solution.ipynb`, like `project_barcode.ipynb` and HW1b.

**Why.** `CONVENTIONS.md`: `NN` is the playlist position. The [49] slot was reserved for the
biopsy practical, which became self-study on 2026-10-13 (#80), so no video sits between [48]
and the architectures lecture.

**Alternatives rejected.** *Keep the old numbers* - files and slide labels would disagree with
the playlist from [49] on. *Keep `49_` on the biopsy notebook* - two files would share 49.
*`HW1c_liver_biopsy_solution.ipynb`* - it would sit next to the older tracked
`HW1c_biopsy*.ipynb` with almost the same name.

**What would change this.** A practical recorded as its own playlist video between two of these
lectures - then everything after it moves up one again. Labels inside the decks' Provenance
blocks and the per-deck DECISIONS logs keep the numbers they were written with; each deck's
Provenance block records the switch.

---

## #82 - HW1b becomes one self-study notebook, generated by a builder, with the dot test at its centre

**Date:** 2026-10-13 · **Status:** active (instructor: "pls improve pedaboofally the photoshop one
as well, we wont be doing it in class as well"; asked one file or two: "One notebook").

**Decision.** `HW1b_photoshop_solution.ipynb` is now generated and executed by
`py_src/build_hw1b_photoshop_nb.py` (extracted from the hand-maintained notebook with a
cell-for-cell round-trip check), and the task copy `HW1b_photoshop.ipynb` is deleted. The seven
functions the old task copy blanked each get a self-grading try-it cell before their solution,
as in the biopsy (#81). Added for self-study: a how-to-use header and five ideas, predict prompts,
a Remember line and check-yourself questions per part, runtime comments on the slow cells. New
explanations: blurring a single white pixel returns the kernel (box -> square, Gaussian -> disc,
motion -> streak, emboss -> rotated 180 degrees, which makes Part 0's correlation-vs-convolution
footnote visible), and a 1D edge profile showing the sharpen overshoot that becomes the halo.

**Why.** The notebook is no longer taught or graded, so a reader needs answers, checks and
reasons, not blanks. Measured while fixing it: the old "box vs Gaussian at matched width"
compared a 25x25 box with a sigma 4.2 Gaussian - different blur strengths - and the difference
it showed (mean 0.0285) was mostly blur amount; matched on spread (box k=15 vs sigma 4.3) it drops
to 0.006, and the real difference is the shape of each point's blur, which only the dot test
shows. Also fixed: Sobel panels on different scales (the magnitude looked weaker than its parts),
a padding claim that contradicted its printed number, stale "Chapter 6" / "practical" text, the
unexplained hue wrap-around in the "keep the reds" mask.

**Alternatives rejected.** *Keep the task + solution pair* - the instructor chose one notebook.
*Keep hand-editing the JSON* - 66+ cells with no generator; a builder makes reruns and audits
possible. *Cut sections (emboss, custom)* - each is short, and emboss now carries the 180-degree
lesson.

**What would change this.** Readers skipping the try-it cells because the solution is one cell
below - then move solutions behind click-to-open blocks; HW1b being graded again - then derive a
blanked copy from the builder.

---

## #81 - The biopsy ships as one executed notebook; readers clear its outputs to predict

**Date:** 2026-10-13 · **Status:** active (instructor, shown the two copies of #80: "i only need
the solution").

**Decision.** Only `49_liver_biopsy_solution.ipynb` is built and linked; the no-output
`49_liver_biopsy.ipynb` is deleted. Its header tells readers to clear all outputs before
working through it, and each exercise keeps a self-grading try-it cell followed by the solution
cell, so the exercises still work inside the one file.

**Why.** The instructor wants one file per notebook. Clearing outputs is one menu click in
Jupyter and Colab and restores what the no-output copy was for.

**Alternatives rejected.** *Keep both copies (#80)* - the instructor declined. *Solutions only in
click-to-open blocks* - the third exercise's answer is a printed table, which needs a cell that
actually runs.

**What would change this.** Readers skipping the clear-outputs step and reporting the predictions
as pointless - then reconsider a no-output copy.

---

## #80 - The biopsy notebook is self-study, shipped as a no-output copy and an executed solution copy

**Date:** 2026-10-13 · **Status:** superseded in part by #81 (one notebook, not two); the rest
stays active (instructor: "i decided not to do this practical and
just provide the notebook for self study so pls improve it pedagigically"). Revisits the
delivery mode of #61 ("instructor-led, no student version") and #65; #65's content stays.

**Decision.** `py_src/build_liver_biopsy_nb.py` writes two notebooks from one source:
`49_liver_biopsy.ipynb` (no outputs, exercise templates, solutions in click-to-open blocks) and
`49_liver_biopsy_solution.ipynb` (executed, solutions filled in). For a reader with no
instructor: every slider task has a "what you should see" answer, each part ends with two or
three check-yourself questions with hidden answers, three code exercises grade themselves
(`check()`; hue by hand, a wrap-around "red" mask, the smallest white-balance shift that breaks
the count), the room's hand count becomes one reader counting the patch with two rules, and the
header adds how-to-use notes, a biology glossary, deck links and a Colab link.

**Why.** With saved outputs, every "predict" prompt is answered right under it, so a lone reader
cannot actually predict; the repo already pairs a task copy with a solution copy (HW1b). Without
an instructor the room count and "on the board" steps had no one to run them. The third
exercise was measured before writing its answer: a 1% cooler shift already moves the count
+18% (133), warmer needs ~3% (-28%), and a 0.5% shift moves the mask area by ~14% in both
directions while the count barely moves.

**Alternatives rejected.** *One executed notebook* - spoils every prediction. *Hiding the
explanations in click-to-open blocks too* - the explanations are the teaching text; hiding them
makes the notebook a quiz. *Exercises whose templates raise* - "Run all" would stop at the first
one; templates print "not answered yet" instead. *More exercises* - the instructor asked to cover
less, more deeply; three keep the parts short.

**What would change this.** Readers reporting that the click-to-open blocks do not render in
their viewer (Colab, VS Code) - then move answers to an appendix at the end; the practical being
taught live again - then restore the room-count steps from #65.

---

## #79 - Robot-learning study guides and quizzes are one Markdown file per week, parsed into the browser

**Date:** 2026-10-13 · **Status:** active.

**Decision.** Each `learning/robot-learning/weekNN_*/study.md` holds the extra comments and the
quiz for that week's lecture and guest talk, in plain Markdown with a fixed convention (`## Lecture`,
`## Lecture quiz`, `## Guest talk`, `## Guest talk quiz`; `### Qn`, options `- A) ...`, the answer in
a `<details>` block starting `**X.**`). `scripts/build_browser.py` parses it strictly (unknown
sections, missing answers, bad option letters, slide numbers or timestamps that do not exist all
raise) and renders it with one pandoc call per file, with pandoc's smart typography off so straight
quotes and hyphens stay as written. The browser shows a Study guide card and a clickable Quiz card.

**Why.** The content has a lot of LaTeX; writing it inside JSON strings would need every backslash
doubled, which is the mistake this repo already makes too often (the heredoc learning). Markdown
also reads fine on GitHub, with the answers folded. Requested 2026-10-12: "add quizes and helpful
extra commetns i can read up for the videos".

**Alternatives rejected.** Quiz data in `browser_content.json` (escaping, unreadable on GitHub);
rendering the quiz as static Markdown only (no click-to-answer, which was the point); shuffling
option order in the browser (the explanations refer to options by letter).

**What would change this.** Wanting quizzes outside the browser (for example as Anki cards or a
printable PDF): then generate those from the same `study.md` files rather than adding a second source.

---

## #78 - LLM-9's cold open uses GPT-2 only: bare, and inside a User / Assistant frame

**Date:** 2026-10-06 · **Status:** active (a constraint, not a preference: no instruction-tuned
model is cached locally, and downloads need the instructor's OK).

**Decision.** LLM-9 opens with two greedy runs of the cached GPT-2 on "How do I reset my
password?": bare (it writes an FAQ page in a loop) and inside "User: ... Assistant:" (it plays
the assistant, unhelpfully, and writes the next "Assistant:" turn itself). The chat-template frame
uses Qwen2.5-0.5B-Instruct's real ChatML, tokenized with its cached `tokenizer.json` (the only
file of that model in the cache).

**Why.** The queue's recommended cold open was the GPT-2 run; an instruct model's answer beside
it would need a download. The two GPT-2 runs already separate the two missing pieces: the role
comes from the prompt, the helpfulness and the end of the turn do not.

**Alternatives rejected.** Downloading Qwen2.5-0.5B-Instruct (~1 GB) for a side-by-side (not
asked); quoting a published InstructGPT example (a different prompt, not reproducible here).

**What would change this.** The instructor approving a download of a small instruct model: then
add its answer to the same question as a third panel (same script, one more `--gpt2` step).

---

## #77 - LLM-8 draws its scaling curves from the 2024 replication's refit, and shows why

**Date:** 2026-10-06 · **Status:** active (made for the instructor while building LLM-8, "do all
queue items").

**Decision.** LLM-8's power-law and iso-FLOP figures use Besiroglu et al.'s (2024) refitted
constants (E 1.8172, A 482.01, B 2085.43, alpha 0.3478, beta 0.3658), not the Chinchilla paper's
published eq. 10 (E 1.69, A 406.4, B 410.7, alpha 0.34, beta 0.28); one frame shows the
difference.

**Why.** Measured in `ml/14_llms/py_src/scaling_figs.py` (grid search, asserted): the published
constants put the compute-optimal split at 50 tokens per parameter at 10^21 FLOPs and 93 at
Chinchilla's own budget, contradicting the paper's headline (~20) and its own trained model;
the refit gives 22 and 18. Curves that contradict the rule on the same slide would teach the
wrong number.

**Alternatives rejected.** The published constants (inconsistent with the 20-tokens rule they
are quoted for); no fitted curves at all (loses the iso-FLOP valleys, the clearest picture of
the trade-off).

**What would change this.** A newer fit that both reproduces ~20 tokens/parameter and is the
accepted reference; or the instructor preferring the published constants with the discrepancy
as the only lesson.

---

## #76 - LLM-7 opens on GPT-2 reciting a software licence, and uses all four real data pieces

**Date:** 2026-10-06 · **Status:** active (queue answers taken as recommended, instructor: "do all
queue items"; the real-pieces question had no recommendation, so all four were taken - a choice
made for the instructor).

**Decision.** LLM-7 (pretraining) is data-led (objective family -> one step by hand -> the data
funnel -> what comes out), opens on the cached GPT-2 reciting the MIT licence, and uses all four
real pieces: the recitation run, the Armenian share of the web, FineWeb's funnel, and samples
during training (Karpathy's run, from the local transcript).

**Why.** One greedy run decided the cold open (2026-10-06, 48 new tokens): MIT licence and Apache
licence recited verbatim, the Gettysburg Address, the Declaration of Independence and lorem ipsum
not at all. Famous is not frequent - the point the data section then explains (Carlini et al.
2022: memorisation grows with duplicates; Lee et al. 2022: dedup cuts it 10x). Each real piece
has a checked source (`ml/14_llms/LLM7_pretraining_OUTLINE.md`, "Facts checked").

**Alternatives rejected.** The July draft's history-led spine (a catalogue of eight models); the
other cold opens (the Armenian share, "15T tokens is N lifetimes", a raw web page) - the share is
kept as a frame, not the hook; a perplexity hands-on (no hands-on in the slides, as LLM-1 and
LLM-6).

**What would change this.** A different cached model that does not recite the licence (re-run
`pretraining_figs.py --gpt2` and re-check), or the instructor preferring the Armenian-share hook.

---

## #75 - LLM-13 teaches LoRA library-free; the practical's library is chosen when the practical is built

**Date:** 2026-10-06 · **Status:** active (instructor, D5 in the interview queue: "Library-free
slides, decide later").

**Decision.** LLM-13's slides build LoRA and QLoRA from the matrices up (a small local LoRA on the
cached GPT-2 where it helps) and name no fine-tuning library; PEFT + TRL vs Unsloth is decided when
the Colab practical is written.

**Why.** The slides' job is the mechanism (B = 0 at step 0, rank, which matrices get adapters, the
4-bit base); a library choice ages fast and belongs with the practical that uses it.

**Alternatives rejected.** PEFT + TRL in the slides (the plan's "every step visible" option);
Unsloth for the practical now (the plan's lean, before the practical exists).

**What would change this.** Writing the practical: then pick, and record the choice here.

---

## #74 - LLM-12 explains inference engines in general; no runtime is taught

**Date:** 2026-10-06 · **Status:** active (instructor, D4: "just overall tell about inference
engines and why they exist at all"). Replaces D4's recommendation (Ollama + llama.cpp).

**Decision.** LLM-12 keeps its quantization core (measured on GPT-2's own weights in NumPy, no
downloads) and adds why inference engines exist - what a serving engine does that a plain forward
loop does not (KV-cache memory, batching, quantized kernels, speculative decoding) - without
choosing or demonstrating a particular runtime.

**Why.** The instructor wants the concept, not a tool tutorial; tools change faster than the ideas
under them.

**Alternatives rejected.** Ollama for first contact plus llama.cpp's measuring tools (the plan's
D4); llama.cpp only; LM Studio.

**What would change this.** A homework or practical that has students run a model locally: it then
needs one named runtime.

---

## #73 - No session limit for the LLM chapter: LLM-8 stays its own session and LLM-14 is built

**Date:** 2026-10-06 · **Status:** active (instructor, D1: "i dont have a limit on amount").
Resolves D1 in `ml/14_llms/LLM_CHAPTER_PLAN.md`.

**Decision.** The chapter runs every planned session - LLM-1 to LLM-14 - with no merges: LLM-8
(scaling) is not folded into LLM-7, and LLM-14 (anatomy of a 2026 LLM) is built, split into two
decks only if it outgrows one.

**Why.** The 10-session short option and the "no LLM-14" option existed only to fit a course end
date; there is none.

**Alternatives rejected.** 13 sessions without LLM-14 (one MoE frame to LLM-4, one KV-cache frame to
LLM-12); the 10-session short option (LLM-7+8, LLM-10+11, LLM-12+13 merged).

**What would change this.** A fixed end date for the course: section 8 of the plan says what to cut.

---

## #72 - Measured timings in the RAG figures are frozen in results JSON; quoted numbers are checked on every redraw

**Date:** 2026-10-06 · **Status:** active (made during the RAG/agents layout pass the instructor
asked for: "commit and start the layout pass").

**Decision.** The two figures that time things on this laptop (L42's brute-force scan,
`l42_index_figs.py`, and the retrieve-then-rerank cascade, `l42_rerank_figs.py`) read their
timings from `ml/ch17_rag/results/l42_brute_force_timings.json` and
`results/l42_cascade_timings.json`. The scripts measure only when the file is missing and then
write it; redrawing a figure never re-times. The files were seeded from the August runs the slides
quote, with that provenance in a `source` field. Every RAG/agents figure script whose numbers a
slide quotes now raises if a rerun changes one (a `QUOTED` dict or an inline check).

**Why.** Two August runs of the same cascade measurement differed by 40% (encode 52.3 vs 37.5 ms,
scan 11.4 vs 8.2 ms per 100k vectors). The layout pass reran each figure script several times; with
live timing every redraw would have printed milliseconds the slide text no longer matches. The
global rule is that raw results are saved first and figures derive from them.

**Alternatives rejected.** Re-time on every run and edit the slide to match (the text would drift
with laptop load). Hard-code the numbers in the plotting code (no provenance, no path back to a
fresh measurement). Drop the measured milliseconds for round numbers (the slides' point is that the
numbers were measured here).

**What would change this.** A new machine or a deliberate re-measurement: delete the JSON, rerun,
and update the slides that quote the numbers (the checks will name them).

---

## #71 - The LLM chapter is numbered in teaching order, LLM-1 to LLM-14: the attention decks L24-L26 become LLM-3 to LLM-5

**Date:** 2026-10-05 · **Status:** active (instructor, in the interview on improving L24: "lets
rename and improve L24 first", then "Renumber the chapter" over "L24 only" and "topic names, no
numbers"). Revisits #66 (deck files keep `L24`-style names until delivery) and the labels of #68.

**Decision.** Every deck in `ml/14_llms` carries its teaching position: L24 -> LLM-3 Attention
(`LLM3_attention.tex`), L25 -> LLM-4 The Transformer block (`LLM4_transformer_block.tex`), L26 ->
LLM-5 Transformers in the world (`LLM5_transformers_in_the_world.tex`), and every later label moves
up by 3 (decoding LLM-3 -> LLM-6, `LLM6_decoding.tex`; ... anatomy LLM-11 -> LLM-14). Files moved
with `git mv`; figure and script names (`l24_*`, `l25_l26_figs.py`) keep their prefixes. One
scripted pass relabeled the live text: the chapter plan, the six decks' bodies (not their
provenance blocks), `attention.qmd`, `sources/README.md`, the figure scripts' comments, the
student-visible callbacks in L21, `rnn.qmd` and L30, pointers in the mech-interp and RAG plans, and
one comment in L39. Records keep the old names: session logs, older DECISIONS entries,
`ATTENTION_CHAPTER_PLAN.md` and the 3b1b manifest (each with a header note), the LLM-1/2/6
outlines, and the audits in the diffusion and AE plans, `MISSING_TOPICS.md`, `00_plan.md` and
`DEFERRED_TODO.md`. `L23_vae.tex:474` and `L23c_gan_applications.tex:427` still say L24; the
pending reorder edits remove both lines.

**Why.** After #67 and #68 the chapter ran LLM-1, LLM-2, L24, L25, L26, LLM-3, ...: two numbering
schemes interleaved, and student-visible callbacks went backwards in name ("Next (L24)" at the end
of LLM-2, "L26, then LLM-3"). The map teaches one order; the names now follow it.

**Alternatives rejected.** Renaming only L24's title and file (two schemes stay). Topic names with
no numbers (the order the map teaches disappears from the file list). Keeping `L24`-style names
until delivery, as #66 said (the instructor chose to renumber now).

**What would change this.** Delivery: decks get their `NN_` playlist number then (`CONVENTIONS.md`)
and the LLM-n names become planning names. A merge or split of sessions (the 10-session cut in the
plan's section 8) means another scripted relabel. Known collision, not fixed: the `llm_training`
paper decks number themselves "LLM-n" too (LLM-4 = LIMA, LLM-10 = InstructGPT); if students meet
both side by side, rename one of them.

---

## #70 - The robot-learning browser comes off GitHub Pages and stays a local tool in the repo

- **Date:** 2026-10-05 - **Status:** active (supersedes #69)
- **Decision:** Revert the `publish.yml` copy step and path trigger added by #69, so `/python_math_ml_course/robot-learning/` is no longer deployed. The browser and its data stay committed in `learning/robot-learning/` and work locally (open `browser/index.html`, or serve the folder for the embedded player).
- **Why:** Hayk had forgotten that this repo's one Pages site is the student course site. Shipping the browser inside it ties every browser update to a full course-site redeploy (and the reverse), and puts it on the student-facing domain. When asked (2026-10-05) he chose "Pages only": take the site down, keep the files in the repo.
- **Alternatives rejected:** keep the subpath (#69); also untrack `learning/robot-learning/` from git (offered, not chosen, so the files stay visible on github.com, and in history either way); a separate repo with its own Pages site (offered, not chosen for now).
- **What would change this:** wanting the browser online again. A separate repo with its own Pages site is then the cleaner route than re-adding the subpath, since it deploys independently of the course site.

## #69 - The robot-learning course browser is a static page baked from the repo files and published as a subpath of the course site

- **Date:** 2026-10-05 - **Status:** superseded by #70 (2026-10-05)
- **Decision:** `learning/robot-learning/browser/` is a hand-written HTML/CSS/JS page that reads one generated `data.js` (built by `learning/robot-learning/scripts/build_browser.py` from the transcripts, `slides.md`, homework and `scripts/browser_content.json`). `publish.yml` copies the folder into `docs/robot-learning/`, so it is served at `https://hayktarkhanyan.github.io/python_math_ml_course/robot-learning/`. Slide frames are committed as 800 px JPEGs (~20 MB); full-size frames stay in the gitignored `_raw/frames/`.
- **Why:** Hayk asked for a browser for the course files and chose GitHub Pages, the subpath and 800 px frames when offered the options (2026-10-05). A repo has one Pages site, already used by the Quarto book, and `publish.yml` already copies a second mini-site (`docs/data_arms`) the same way. No framework or math library: pandoc turns the slide LaTeX into native MathML at build time (165 equations in week 5 render with none zero-width or overflowing, checked in Playwright), so the page works offline and has no dependencies to keep updated. Building `data.js` locally and committing it keeps CI unchanged except for one `cp` - CI could not rebuild it anyway, because `slides.pdf` and `_raw/` are gitignored.
- **Contents lists:** 15 of 21 videos have YouTube chapters, used as-is. The 5 lectures without (weeks 1, 3, 8, 9, 11) get a list estimated by aligning slide sections to transcript minutes (TF-IDF + monotonic DP), labelled "estimated" in the UI.
- **Alternatives rejected:** a separate repo with its own Pages site (zero risk to the course site, but a second repo to keep in sync); full 1280 px frames (41 MB, twice the repo growth for sharper small text); no frames online (loses the original slides on the web); a JS framework or KaTeX/MathJax (more weight, CDN or vendored fonts, nothing gained over MathML for static pages); rendering the pages with Quarto (the book only renders its chapter list, and the browser needs custom interaction: video seeking, transcript following, search).
- **What would change this:** the copy step ever breaking the course-site deploy (move to a separate repo); frames needing frequent rebuilds (repo growth - switch to a release asset or LFS); browsers dropping MathML Core support (vendor KaTeX).

## #68 - Embeddings and position get their own session (the new LLM-2), between tokenization and attention

**Date:** 2026-10-04 · **Status:** active (instructor: "id like positional encodings to be there,
were going left to right"; the rest picked from options). Revisits #67's order and #64's home for
the embedding primer. Revisited 2026-10-05 by #71: the labels below were renumbered again (L24 is
LLM-3, decoding LLM-6, anatomy LLM-14).

**Decision.** A new session, LLM-2 "From IDs to vectors: embeddings and position", sits between
LLM-1 tokenization and L24 attention. Every later LLM-n label shifts by one (decoding is now LLM-3,
... the optional anatomy deck LLM-11). It takes L24's three-frame embedding primer and L25's
five-frame Position section, and all of position from the anatomy deck: learned tables (GPT-2),
sinusoids, RoPE, and a short intuition-only tail on long context (why RoPE breaks past its training
length, stretching the clock, ALiBi and NoPE). L24 and L25 are treated as reference material to be
reworked later, not as decks to keep in sync now. word2vec stays in LLM-4 pretraining. The map gets
its own Position stage between Embedding and Attention.

**Why.** The forward pass is `wte[id] + wpe[pos]`, then the blocks: position comes before attention,
and the chapter teaches along the forward pass (#67). Before this, position was five frames inside
the block lecture and RoPE was parked in an optional deck at the end of the chapter.

**Alternatives rejected.** Copying the frames and leaving L24/L25 untouched (students see the same
material twice). Moving only position (LLM-2 would be a position deck with the embedding table
still in L24). Position inside the Embedding stage of the map (less redrawing, but position never
gets its own box). One frame for the long-context tail, or the full formulas (PI, NTK, YaRN): the
instructor wants the time on the important ideas, not the technical variants.

**What would change this.** Position does not land without attention: the reason to add it is that
attention ignores order, and attention comes one session later. If students cannot follow the
forward reference ("the next layer weighs vectors by their content, and a weighted sum ignores
order"), move LLM-2's position half after L24 and keep the embedding half where it is.

---

## #67 - The LLM chapter runs left to right along the forward pass, with a "you are here" map in every session

**Date:** 2026-10-04 · **Status:** active (instructor, choosing between two options for each).
Revisits the order inside the block from #63. Revisited 2026-10-04 by #68: embeddings and position
became their own session (LLM-2) before attention; later labels shifted by one.

**Decision.** Order: L21 -> LLM-1 tokenization -> L24 attention -> L25 block -> L26 transformers in
the world -> LLM-2 decoding -> LLM-3 ... LLM-7 -> RAG -> agents -> LLM-8 quantization -> LLM-9 LoRA
(-> LLM-10). Every session opens with a two-part map, one frame per part, with its own stages lit
and earlier ones in full colour, and ends with the next session's frame. Part 1 is one real
forward pass (GPT-2 small on "The cat sat on the": text, token IDs, embeddings, attention and MLP
x N, LM head, top-5 probabilities, the chosen token looping back); part 2 is the life of a model
(pretrain, scale, post-train, prompt, evaluate, quantize, LoRA) as small drawings. Figures:
`ml/14_llms/py_src/llm_roadmap.py`. The same day's first version, two rows of text boxes on one
frame, was rejected by the instructor as not nice enough.

**Why.** Instructor: one picture of the whole model, and each session shows "okay, this session we
are doing this part", for "a nicer story". Teaching along the forward pass makes the map fill in
from left to right.

**Alternatives rejected.** Attention first (L21 -> L24-L26 -> tokenization), which answers L21's
cliffhanger in the very next lecture; the instructor chose the strict order and accepted that the
answer waits one lecture (L24's cold open restates the question). A one-row map (forward pass
only): pretraining, scaling, post-training, quantization and LoRA would each light the whole model.
Text boxes on one frame (built first, rejected). Schematic numbers in the forward pass: GPT-2 is
cached locally and one forward pass is cheap, so the IDs, vectors, attention and probabilities
are real (`ml/14_llms/results/roadmap_gpt2.json`).

**What would change this.** Students arriving at L24 without L21's alignment question -> move
LLM-1 behind L26. A session that does not belong to one box -> drop the map from that session
rather than inventing a box.

---

## #66 - Attention and the LLM lectures share one chapter folder, `ml/14_llms`; the RNN folder becomes `ml/13_rnns`

**Date:** 2026-10-04 · **Status:** active (instructor: "rename the ch7_rnn to 13_rnns and
ch9_attention to 14_llms and start concentrating all relevant files in that folder"). Revisited
2026-10-05 by #71: the deck files no longer keep `L24`-style names; they are numbered in teaching
order.

**Decision.** `git mv` both folders (commit f474f3b: a pure move plus path pointers; history follows
with `git log --follow`). L24-L26 and LLM-1 to LLM-10 live in `ml/14_llms`, and the chapter plan
moved in. The source decks are copied, not moved, into `ml/14_llms/sources/`: 15 `misc/dl4nlp`
decks and 16 `ml/llm_training` paper decks (tracked files only, 202 files, 17.7 MB). Deck files
keep their `L20`/`L21`/`L24`-`L26` names until delivery, because `NN_` is the playlist position
(CONVENTIONS).

**Why.** The attention lectures are the first half of the LLM story; one folder holds everything
the block needs. This resolves the plan's D7, where I had recommended a separate LLM folder and
cited #1 for it. That citation was half wrong: #1 put attention, transformers and the
LLM-training track in one ch9 folder, and "split rather than absorb" was only its revisit trigger.

**Alternatives rejected.** A separate LLM folder next to the attention one (plan D7). Moving the
source decks instead of copying: `ml/llm_training` is still a live site page, and `misc/dl4nlp` is
the instructor's earlier course. Copying the supporting projects as well (`misc/grokking` 11.3 MB,
`ml/claude_projects/armenian_glitch_token_hunt`, the LMU slides in `ml/dl4nlp/` 66 MB): each feeds
a frame or two, so `sources/README.md` points to them instead.

**What would change this.** The copies drifting from originals that keep being edited -> pick one
home and delete the other. The folder getting unwieldy (13+ decks plus sources) -> move
`sources/` out.

---

## #65 - The biopsy practical is rebuilt around five ideas; the brightness cap and the cross-stain test go

**Date:** 2026-10-04 · **Status:** active, delivery mode revisited 2026-10-13 by #80 (instructor: "cover less staff but do it in a better
and more detailed way"; "looks like youre approaching this as a client project and not a
teaching material"; slide B "fat only"; the nucleus kernel "just as bonus"; "room count is
fine"; sliders: "if it works in jupyer its good enough"). Revisits the content of #61.

**Decision.** `49_liver_biopsy_solution.ipynb` (built by `py_src/build_liver_biopsy_nb.py`) is
organised around five ideas - hue vs brightness, erosion/dilation as min/max, connected
components with no answer key, thresholds where the histogram is low, rules breaking under a
scanner shift - each with a predict prompt, an intuition figure and a "Remember" line. The
nuclei rule drops the brightness cap (shown, explained with a brightness profile, rejected).
Sobel shrinks to one cell; blur-vs-opening, the size histogram and the scar measurement go.
Slide B measures only fat, with the vessel found as the one outsized blob. The cross-stain
"honesty test" becomes a simulated scanner shift on slide A. An `ipywidgets` slider (installed
into `ma`, 8.1.9) drives the two knobs; a Mexican-hat kernel is an optional bonus.

**Why.** Measured on the 600x600 crop: the cap `V < 0.78` sat on the peak of the nuclei-hue
pixels' brightness (61% within +-0.04, vs 11% of coloured pixels within +-5 deg of the hue
edge), so nudging it moved the count 82 -> 24 / 134 while the hue edge moved it 113 -> 112 /
127; it also shredded the pale hepatocyte nuclei, and with no cap the count sits at 113 for any
cap >= 0.86. The old test ran a green-scar rule on an H&E slide and got 0%, which is the correct
answer, not a failure. The fair test (same slide, simulated scanner): exposure x0.92 / x1.05
gives 112 / 112 (capped rule 123 / 30); white balance R/B +-4% gives 74 / 136, the 136 being
islands in a mask that covers 55% of the crop.

**Alternatives rejected.** *Keep the cap and teach "report the cliff"* (#61) - teaches carrying
a fragile number instead of where a threshold belongs. *A roundness filter for fat droplets* - a
new formula, a calibration problem (a digital disc scores 0.63 on a boundary-pixel perimeter)
and two more knobs, for a better number the class does not need. *`binary_fill_holes`* - added
1,198 px to the whole crop, invisible in the zoom, and it filled the cooler-white-balance flood
into a few giant blobs (count 53), hiding the failure. *Hand-annotated nucleus points for a real
score* - instructor: the room count is enough. *A real second-scanner H&E image* - would need
sourcing; the simulation is labelled as one.

**What would change this.** The slider not running on students' machines (keep the static sweep
figure only); the p(t) dt argument losing the room; a real H&E image of the same tissue from
another scanner becoming available (replace the simulation).

---

## #64 - The RNN chapter stays a quick lecture: tokenization, temperature and embeddings move to the LLM chapter; its language-model demo becomes real

**Date:** 2026-10-03 · **Status:** active (instructor, item by item, on a list of proposals).
Revisited 2026-10-04 by #68: the embedding primer moves from L24 to the new LLM-2.

**Decision.** L21 loses its tokenization section (trilemma, subwords on a real tokenizer, the
Armenian tax), its embeddings frame and the temperature knob; they move to the LLM chapter
(`ml/LLM_CHAPTER_PLAN.md`, LLM-1 / LLM-2, embeddings with attention and LLM-3). "One-hot and its
poverty" stays, moved to L20. The epilogue on recurrence in 2026 shrinks to a teaser (detail ->
LLM-10). L21's three illustrative char-LSTM frames are replaced by a real GRU trained on the ch11
surnames (`ml/ch7_rnn/py_src/surname_gru.py`). L21 gains a word-alignment grid after the
bottleneck; L20 gains an on-ramp from [29]'s exponential smoothing.

**Why.** Instructor: "RNNs are supposed to be more of a quick lecture", and topics that belong to
language models should be taught there, once. The alignment grid was kept because it makes the
point attention answers: the bottleneck is not only that C is small, but that every decoder step
gets the same C while each needs a different part of the input (the capacity argument alone leads
to "make C bigger"). Measured numbers for the real demo, reproduced from the chapter practical:
GRU best validation loss 1.605 at epoch 30 vs 1.673 for the ch11 3-letter-window MLP; on the
validation name բեկյան, P(ա | բեկյ) = 0.97 and P(ն | բեկյա) = 0.99; 660 of 689 surnames end in
-յան; 0 of 10 samples at the best epoch are copied from the training list.

**Alternatives rejected** (proposed, declined by the instructor): a "design challenge" cliffhanger
naming cosine similarity, softmax and KNN as the tools; a frame on the hidden state as a
contextual embedding; a "keep this test" plant on the shuffle-test frame; an embeddings callback
to the ch11 `nn.Embedding`; lag features as a third fixed-window example.

**Reopens.** `RNN_CHAPTER_PLAN.md`'s locked "tokenization: in scope, with emphasis" (July, made
when no LLM chapter existed to hold it), and L21's July "no real training runs" scope, for the
three language-model frames only (already reopened once for the memory frame, #39).

**What would change this.** If the LLM chapter is cut or shrunk below LLM-1, tokenization has no
home: restore the L21 section from `git show 6013bcc:ml/ch7_rnn/L21_road_to_attention.tex`.

---

## #63 - The language-model block comes before the autoencoders

**Date:** 2026-10-03 · **Status:** active (instructor decision). Supersedes #62. (Written as #61;
renumbered the same day after a parallel session also used #60/#61.) Revisited 2026-10-04 by
#67: inside the block, tokenization (LLM-1) now comes before attention.

**Decision.** After the CNN chapter: RNN (L20, L21) -> attention (L24-L26) -> the language-model
chapter (`ml/LLM_CHAPTER_PLAN.md`) -> RAG -> agents -> autoencoders (L22, L23) -> GANs (L23b,
L23c) -> diffusion (L27-L31).

**Why.** #62's order (autoencoders first) kept the text thread unbroken but left the VAE's closing
cliffhanger ("VAE samples are blurry", answered by GANs and then diffusion) waiting ~15 lectures
behind the LLM block. This order keeps both threads unbroken: text (RNN -> attention -> LLMs) and
generative (AE -> VAE -> GAN -> diffusion). It is also the cheapest to adopt: L22's reference to
the RNN, `HW1_sae_rnn` and L23c's callback to L21 all work as written; only `L23_vae.tex:473` and
`L23c_gan_applications.tex:427` need rewording.

**Checked before deciding** (instructor asked whether the LLM block needs autoencoders): zero
references to autoencoders / VAE / L22 / L23 in `ch9_attention`, `ch17_rag` and `ch18_agents`; the
LLM source decks mention "denoising" only for T5/BART span corruption. The chapters that do depend
on autoencoders - mech interp (sparse autoencoders, `xx_features.tex:261`), VLM (VQ-VAE,
`L34_vlm_drawing.tex:86`), JEPA (`L39_jepa_objective.tex:76`), diffusion (latent diffusion) - all
come after L22/L23 in this order and must stay there.

**Alternatives rejected.** *#62's order (AE -> RNN -> attention -> LLMs)* - the VAE cliffhanger gap
above. *The original order (RNN -> AE -> GANs -> attention)* - four lectures between L21's
cliffhanger and L24's payoff.

**Cost accepted.** Autoencoders and the generative block move toward the end of the course, where
cuts are likeliest (45 built decks remain after L16). Autoencoder-flavoured ideas inside the LLM
block (masked LM as denoising, MLA's low-rank KV bottleneck) are taught without the autoencoder
callback, using PCA (ch10) instead. Mech interp cannot be scheduled before L22.

**What would change this.** A decision to cut the generative block for time - then move L22/L23
back up behind CNN (#62's order) so they still get taught.

---

## #62 - After CNN: autoencoders, then RNN, then attention, then a language-model chapter

**Date:** 2026-10-02 · **Status:** superseded by #63 (2026-10-03). (Written as #60; renumbered
2026-10-03 after a parallel session also used #60/#61.) The language-model chapter's
contents are a draft awaiting approval: `ml/LLM_CHAPTER_PLAN.md`, open decisions D1-D7.

**Decision.** The deep-learning order after the CNN chapter becomes autoencoders (L22, L23) -> RNN
(L20, L21) -> attention (L24-L26) -> a new language-model chapter -> RAG (L41-L43) -> agents
(L44). Before, RNN came before autoencoders, and the two GAN decks sat between the autoencoders and
attention.

**Why.** Instructor's call. Two gains found while checking the cross-references: L21's cliffhanger
("what if the decoder could look back at all the encoder states?") now lands in the very next
lecture - L24 already opens with "Last chapter ended on a cliffhanger", which the old order made
false by putting four lectures in between. And `HW1_sae_rnn` (a sparse autoencoder reading a GRU's
hidden state) needs both chapters, so it becomes the homework of the RNN chapter, which had none.

**Alternatives rejected.** *Keep RNN before autoencoders* (`AE_CHAPTER_PLAN.md` decision 2) - its
only advantage was that L22's sparse-autoencoder section could treat the RNN as already taught.

**Cost accepted.** `L22_autoencoders.tex:672` and `L23_vae.tex:473` need rewording;
`HW1_sae_rnn` moves to the RNN chapter; `_quarto.yml`, the qmd title numbers and `ml/00_plan.md`
change. Where the GANs go is still open (plan D2).

**What would change this.** Students reaching L22's sparse-autoencoder section and not being able
to follow it without RNN background - then move that section into the RNN chapter rather than
revert the order.

---

## #61 - The practical after L16 is the liver biopsy, rebuilt for class; HW1c homework retired

**Date:** 2026-10-03 · **Status:** active, content revisited 2026-10-04 by #65 (instructor: "i
like the biopsy one more ... improve it pedagogically, remove the cheese thingies"; "practical
only")

**Decision.** `ml/12_cnn/liver_biopsy_solution.ipynb`, generated and executed by
`py_src/build_liver_biopsy_nb.py`, instructor-led, no student version. It replaces the HW1c
homework: `HW1c_biopsy*.ipynb` stay in the repo but are no longer linked from `12_cnn.qmd`; HW1b
and the barcode project now point to "the biopsy practical". The traffic-light practical (#60)
stays in `ml/12_cnn/traffic_light/`, unlinked.

**Why.** Rewritten for teaching rather than grading: the clinical question first; Sobel as a
short first look that motivates colour (HW1c's edge-orientation task fed nothing downstream);
real opening (erosion, then dilation - what L16 now teaches by hand) instead of blur +
re-threshold (82 vs 90 nucleus-sized blobs: the cleaner barely matters); the room's hand count
of one patch as the only ground truth; predict-first prompts before the RGB 9x jump and the
brightness-cap cliff (-71% / +63% for a 0.04 nudge, vs -7% / +11% for 5 degrees of hue). The hand
count also exposed an overclaim kept from HW1c: blobs over 3x the median are mostly single large
nuclei in the counted patch, not merges - the notebook now says so.

**Alternatives rejected.** *Keep HW1c as homework and add a separate practical* - two notebooks
on the same two images. *The traffic-light practical (#60)* - the instructor preferred the biopsy.

**What would change this.** Students needing a graded exercise on this material again - then
derive a task version from the builder.

---

## #60 - The practical after L16 reads traffic lights with classical vision only; CNNs wait

**Date:** 2026-10-02 · **Status:** superseded by #61 (instructor preferred the biopsy,
2026-10-03; the notebook stays in `ml/12_cnn/traffic_light/`, unlinked). Originally: active
(instructor's choice: "i dont wanna do cnn yet, that will be in the next practical";
instructor-led, solution notebook only, the CNN only as a teaser)

**Decision.** `ml/12_cnn/traffic_light/`: read red / yellow / green / off from small crops with
HSV, kernels, morphology and connected components; split tune / test / five sealed junction
cameras; end on the tiny CNN's measured numbers. Data (3.1 MB) is packed from
`ml/claude_projects/traffic_light_state` with the exact boxes that project scored.

**Why.** It reuses HW1b (HSV, kernels) and HW1c (connected components, "rules break on a new
slide") on a task with labels, so the HW1c lesson becomes measurable. Measured 2026-10-02: a
5-line colour + position fusion gets tune 97.2% / test 96.8% / new cameras 72.5%, against the
project's expert rule's 98.6% / 96.0% / 59.5% - the over-tuned rule wins only where it was
tuned. The new cameras show concrete, visible failures (Japanese horizontal lights put green on
the left; a sun phantom in Nashville).

**Alternatives rejected.** *"Learn the filter" (fit kernels by gradient descent)* - uses
PyTorch and training, which the instructor wants in the next practical. *Fashion-MNIST CNN
(the old HW1 Part B)* - a CNN, and a rerun of L16's payoff slide. *Biopsy nuclei with a CNN* -
segmentation is L19. *Document scanner (Canny + warp)* - no labels, no measurable lesson; the
barcode project already covers a classical pipeline.

**What would change this.** Students finding the classical toolkit too thin to hold 90 minutes,
or the next practical not reusing these crops - then the teaser should point at whatever it
trains instead.

---

## #59 - L17 tells the ImageNet decade in order; L16's Fourier detour moves to an appendix

**Date:** 2026-10-01 · **Status:** active (instructor's review notes, `l16`/`l17_todo.md`)

**Decision.** L17 runs chronologically: ImageNet (dataset first, then the error chart) -> LeNet,
AlexNet, ZFNet -> 2014's two answers, VGG (depth from stacked 3x3 filters) and GoogLeNet
(Inception, 1x1, GAP) -> ResNet -> after ImageNet -> a 2026 epilogue. The two "pioneers today"
frames ("The pioneers today", "One paper, three fates") are cut. In L16 the four Taylor/Fourier
frames move behind `\appendix`, pointing to the optional deck `dl_cnn_conv_math`.

**Why.** Instructor, item by item: "change slide order" (ZFNet/GoogLeNet/VGG out of sequence),
"remove pioneers slides 33, 34", "move the taylor detour into very end as an appendix". The old
L17 order presented VGG before the receptive-field argument that motivates it, and GoogLeNet's
facts after unrelated frames.

**Alternatives rejected.** *Keep the order, add forward references* - the instructor asked for a
reorder. *Delete the Fourier frames* - they answer "why are big convolutions done with FFTs",
and the instructor asked for an appendix, not a cut.

**What would change this.** A delivery where the appendix is never reached and nobody asks -
then it can live only in `dl_cnn_conv_math`.

---

## #58 - The CNN slides point to the Gesture Snake practical instead of promising HW2-HW4

**Date:** 2026-10-01 · **Status:** active (instructor's choice, offered as three options)

**Decision.** Every slide promise of a homework that does not exist now points to the Gesture
Snake practical (`ml/12_cnn/gesture_snake/`, #56) where it fits, or says something true in its
place: L16's payoff box ("CIFAR-10, HW2 ... the gap becomes a chasm") -> train a CNN like this on
your webcam photos; L17's recap CIFAR-10 grid ("HW2's arena") -> a Gesture Snake box; L18's
"measure the real curves on Oxford-IIIT Pets in HW3" -> the practical measures from-scratch vs a
frozen ResNet-18 (its Part 7); L18's "the audit that matters ... (HW3)" -> Grad-CAM on your thumb
model (Part 5); L19's "turn this knob in HW4" -> what a too-high / too-low NMS threshold does;
L19's Next box -> the practical. L17 also gained the frame "When averaging away *where* hurts"
(#57's measured flatten 77% / GAP 25% / ResNet-18 probe 99.6%), approved in the same round.

**Why.** HW2 (CIFAR-10), HW3 (Oxford Pets) and HW4 (YOLO) were never built, and L16's "chasm"
was never measured. The practical exists, and measures what L16-L18 talk about: a small CNN, a
pretrained trunk with a new head, Grad-CAM, and the flatten-vs-GAP question.

**Alternatives rejected.** *Remove the promises without a pointer* - loses the bridge from the
lectures to the only CNN-training exercise. *Leave them* - students would look for homeworks that
do not exist.

**What would change this.** A CIFAR-10 / Pets / YOLO homework actually gets built - then point
the matching slide back at it. (`12_cnn.qmd` followed the same day: a Gesture Snake section, and
the "HW2-HW4 - TBD" list removed.)

---

## #57 - The gesture practical's small CNN keeps a flattened head; L17's global average pool is the counter-example

**Date:** 2026-10-01 · **Status:** active, revisited 2026-10-01 (see the end of this entry)

**Decision.** `small_cnn()` in `ml/12_cnn/gesture_snake` ends with Flatten + Linear(64·8·8, 5)
(44,293 weights), trained 20 epochs, batch 32. The GAP version stays in the notebook as Part 4b,
so students measure the difference themselves.

**Why.** A known-answer test (1,000 synthetic crops: a disc with a bar in the labelled direction,
or no bar; 2 fake users x 2 bursts) where ResNet-18 features + logistic regression score 99.6%.
The first build (GAP head, 12 epochs, batch 64) scored 21% - chance. Diagnosis, no augmentation,
16 epochs: GAP head train 0.39 / held-out 0.25, flatten head 0.94 / 0.77. With augmentation, the
flatten head reaches 0.80 held-out at 20 epochs (265 s on 2 threads). The full notebook on the
same set, with augmentation: flatten 77.2%, GAP 24.6%. The GAP model memorizes 64
images when asked (loss 0.004), so the loop is sound: the task's answer is *where* the thumb is
relative to the fist, GAP averages position away, and this net's last features see only ~36 px.
Same run found an int32-label bug (Windows numpy default) that `augment` had been hiding.

**Alternatives rejected.** *Keep GAP, train longer* - 384 steps, smaller batches and a one-cycle
schedule all stayed at 20-25%. *Deeper net so GAP works* - untested, and costs student CPU time.

**What would change this.** Real recordings on which the GAP head matches the flatten head.

**Revisited 2026-10-01, on the instructor's recordings** (500 crops, 2 bursts per class, train on
burst 1, validate on burst 2): both heads fail - flatten 27.2% after the last epoch (78.4% at its best
epoch, the curve swinging 20-78%), GAP 22.0%. A comparison where both lose shows nothing, so Part 4b
was cut from the notebook (instructor: no more bursts; "the model fails" is the point, and the
frozen ResNet-18 at 64.4% is the rescue). The flattened head stays, for the synthetic result above.

---

## #56 - The CNN chapter's training practical: steer Snake with your thumb, on your own recordings

**Date:** 2026-09-30 · **Status:** active, revisited 2026-10-01 (task chosen by the instructor; data
plan and code built while the instructor was away; the stubbed student version was dropped on
2026-10-01 - instructor: "no need for student version")

**Decision.** `ml/12_cnn/gesture_snake/`: students record five classes (thumb up / down / left /
right, nothing) with `record_gestures.py`, train on a laptop CPU in `gesture_snake_solution.ipynb`, and play
Snake live with `play_snake.py`. `gesture_common.py` is the single definition of the classes, box,
mirror, crop and tensor format; models cross from notebook to game via `torch.export`
((N, 3, 128, 128) RGB in [0, 1] -> 5 logits). Validation holds out whole **bursts**.

**Why.** A live webcam demo works when training and play use the same camera, so students record
their own data. Frames 0.1 s apart are near-copies, hence the burst split (the notebook measures a
pixel 1-NN on random vs burst splits). 90 HaGRID photos (up / down / nothing) test on strangers.

**Alternatives rejected.** *Kaggle ASL alphabet* - one signer, one room, 3,000 consecutive frames
per letter (the reported 99% is memory), 1.1 GB; Otsu hand segmentation found the hand in 3 of 13
sampled frames (a skin-coloured skylight frame). *ASL-HG* (2026, 10 signers) - download size
unverifiable. *Sign Language MNIST* - 28 px, nothing left for CV, saturates. *Doodles, digits,
faces* - the instructor preferred gestures. *Mashtots letters* - instructor declined. *HaGRID as
training data* - 41 GB per gesture archive, and the HF row API rate-limits after ~10 calls.
*Zenodo 11077462 thumb left/right* - in-car photos, not hand crops; deferred (DEFERRED_TODO).

**What would change this.** The self-recorded model cannot play in class -> ship starter data or
default to the ResNet probe; students cannot run Python locally -> Colab snapshot mode.

---

## #55 - The CNN chapter moves to `ml/12_cnn/` before it is delivered

**Date:** 2026-09-30 · **Status:** active (instructor's call)

**Decision.** `ml/ch6_cnn/` -> `ml/12_cnn/` and `cnn.qmd` -> `12_cnn.qmd` (`git mv`, history kept),
following #22. The page carries `aliases: [/ml/ch6_cnn/cnn.html]` (#48); a cross-directory alias
needs the leading `/` per the Quarto docs. The decks keep their `L16`-`L19` names until they are
delivered and get their playlist numbers.

**Why.** The sidebar already shows CNN as 12 (#49), so the folder now matches what students see.
Renaming before delivery means new work lands in the final folder. 69 files were swept
(`git grep`, the folder is fully tracked). Load-bearing ones: `_quarto.yml`, the raw-GitHub base URL
in the 5 CNN notebooks (Colab downloads), and `ch19_mech_interp/py_src/vision_attribution.py`
(reads `fig/src_pomegranate.jpg`). The rest are comments and plans. `check_links.py`: 97 pages,
0 broken. History (older entries here, `_work_sessions/`, `_learnings/`) keeps the old name.

**Alternatives rejected.** *Rename at delivery, as ch11 was* - the folder name was never tied to
delivery, only the deck numbers are. *Keep `cnn.qmd`* - breaks the `NN_chapter.qmd` convention
that `11_neural_networks.qmd` follows.

**What would change this.** Untested: whether the `/`-rooted alias resolves under the
`/python_math_ml_course/` subpath on GitHub Pages. Check `.../ml/ch6_cnn/cnn.html` after the next
deploy. Still open: ~15 student-visible "ch6" / "Chapter 6" CNN callbacks in other decks (L20, L22,
L26, L33, L37, ch19 vision circuits) and in the CNN notebooks.

---

## #54 - The name inventor splits start padding (`^`) from end-of-name (`.`): 40 symbols in, 39 out

**Date:** 2026-09-30 · **Status:** active (instructor's call) · **Supersedes** the single-token part of #46

**Decision.** In `ml/11_neural_networks/47_name_inventor_solution.ipynb`, `^` (code 39) pads
contexts and is never a target; `.` (code 0) is the stop answer and never appears in a context.
The model (renamed `NameMLP` -> `SurnameMLP`) takes `V_in = 40` rows in the embedding table and
`V_out = 39` outputs in the softmax. #46's other half stays: `encode()` raises on
out-of-alphabet input such as ը.

**Why.** The instructor asked twice why `.` did two jobs; the explanation did not land, so it
would not land for students either. With two tokens the roles are visible everywhere - `^^^`
contexts, and a bigram table with a `^` start row and a `.` end column. The output stays 39
classes, so uniform guessing is still log 39 = 3.664 and the bigram baseline is unchanged
(1.948). Cost, stated in section 2 of the notebook: the `.` embedding row is never read, so it
never trains (8 idle weights of 8,551); and the extra row shifts initialization, so every
trained number moved and was re-verified.

**Alternatives rejected.** *Keep one `.`* (#46) - correct, but confusing. *One shared
40-symbol vocabulary* (LLM-style special tokens) - `^` becomes a never-correct 40th output the
model must learn to push to zero, and uniform guessing becomes log 40. *Separate 39-in / 39-out
code spaces* - no idle row, but code 0 would mean `^` on input and `.` on output: the same
double duty, only renamed.

**What would change this.** Variable-length batching (an RNN or transformer version) - then a
padding token distinct from the start token.

---

## #53 - Link checking is a manual tool, not a CI gate

**Date:** 2026-09-28 · **Status:** active

**Decision.** `non_essential/check_links.py` (source mode offline, `--live` crawls the deployed
site) is run by hand. The publish workflow does not fail on broken links.

**Why.** Instructor's call. Evidence that some check is needed: the 2026-09-25 CI run printed 15
"Unable to resolve link target" warnings and passed, and a crawl then found 24 dead internal links
and 9 dead YouTube videos on the live site. External links rot on their own schedule, so a gate on
them would fail builds for reasons unrelated to the push.

**Alternatives rejected.** *Fail the build on Quarto's link warnings* - cheap, but the instructor
did not want deploys blocked. *A third-party link-checker action on a schedule* - another
dependency to maintain for a manual-sized problem.

**What would change this.** Broken links reaching students again despite the tool, e.g. the next
live crawl finding internal breakage that source mode would have caught before the push.

---

## #52 - Textbooks are linked from the course Drive folder, never from the repo

**Date:** 2026-09-28 · **Status:** active

**Decision.** Reading assignments link to each book's file in the public "Դասագրքեր" Drive folder
(`https://drive.google.com/file/d/<id>/view`). `bibliography/` stays untracked.

**Why.** The 7 links on math/00 and math/01 pointed into `bibliography/`, which was never
committed, so all 404'd on the site. Committing the four linked books would add ~126 MB to the
repo permanently. All four were already in the Drive folder the home page links to (checked
publicly reachable: HTTP 200, no login redirect). Page numbers in the assignments still hold -
the old Poole link was the pages 1-400 split of the same book.

**Alternatives rejected.** *Commit the PDFs* - repo size, forever. *Link the folder only* -
students would have to find the book themselves.

**What would change this.** Drive links dying or the folder going private; then Git LFS or a
release asset.

---

## #51 - No placeholder links on rendered pages; templates use checkable fake targets

**Date:** 2026-09-28 · **Status:** active

**Decision.** A link on a rendered page either works or does not exist. 212 placeholder links
(`[..]()`, `[..](ToDo)`) and 39 headings left empty by their removal were deleted from 50 pages,
plus 8 empty header-image stubs ("Artist Name" credits). The three templates now use obviously
fake targets (`NN_topic`, `NN_name`, `VIDEO_ID`, `URL`) that `check_links.py` flags if a copy
leaves them unfilled, and keep optional blocks (header photo, 🎲 footer) inside HTML comments.

**Why.** Instructor's call after the link audit. The templates were the source: 22 pages carried
the same `href="ToDo"` Colab badge, 7 a badge to a notebook that never existed. An empty link
looks clickable and goes nowhere; a fake-but-named target is caught by a check.

**Alternatives rejected.** *Keep them as reminders* - students see them, and nothing flags a
forgotten one. *Plain-text `TBD`* - still allowed for missing content (CONVENTIONS, QMD
structure), just not dressed as a link.

**What would change this.** A need for per-page "coming soon" lists, which should then be plain
text or a tracked TODO file, not links.

---

## #50 - The home page is a welcome page; the sidebar is the table of contents

**Date:** 2026-09-28 · **Status:** active

**Decision.** `index.qmd` keeps the welcome callout (key links, status, schedule, questions), the
"site in progress" note, the links block and the footer - 76 visible lines, down from ~1,140.
The per-lesson listing is gone (in git history at 5983327); the hidden AI-generated drafts at the
end stay, commented out.

**Why.** The page said itself it was unmaintained past the Python part, repeated the sidebar,
showed an "XX Template" block and an internal-notes callout, and an unclosed callout at line 51
had put 95% of the page inside one note box.

**Alternatives rejected.** *Fix and keep the listing* - two tables of contents to keep in sync,
and the one nobody updated went stale within a term.

**What would change this.** Wanting per-lesson summaries back; they belong on each lesson's page.

---

## #49 - Sidebar chapter numbers follow `_quarto.yml` order; folder names do not change

**Date:** 2026-09-28 · **Status:** active

**Decision.** Page titles read `"NN Title"` (no colon after the number, no em dash). The legacy
deep-learning chapters display 12-27 in sidebar order (CNN 12 ... Subliminal Learning 26, LLM
Training 27), GANs keep their sub-chapter letter as `14b`. Math titles 27 and 28 were off by one
(two "29"s, no "27") and now match their files.

**Why.** The ML sidebar showed 06-11 twice (`ch6_cnn` "06" after "11 Neural Networks"), which
CONVENTIONS already warned about. Titles change no URL; the `chNN_` folder renames (#22's pending
pass) stay a separate job.

**Alternatives rejected.** *Drop numbers from legacy titles* - inconsistent with "NN Title".
*Rename the folders now* - changes URLs and deck paths for 16 chapters; out of scope.

**What would change this.** The `chNN_` folder renumbering: it should adopt these numbers so
folder and title agree, or update the titles in the same pass.

---

## #48 - Page files are lowercase; renamed pages keep their old URLs via Quarto aliases

**Date:** 2026-09-28 · **Status:** active

**Decision.** Eight `python/` notebooks were renamed to lowercase with `git mv` (`01_Intro` ->
`01_intro`, ...), and each carries `aliases: [<Old>.html]` so the old URL redirects.

**Why.** Windows ignores case, the Linux build does not: mixed-case names caused 8 of the 24 dead
internal links (e.g. `python/01_intro.ipynb` vs `01_Intro.ipynb`). Two files were even lowercase on
disk while git stored them capitalized. Old URLs are in circulation (`misc/solo/python_topics.csv`
and its xlsx, likely YouTube descriptions and Telegram posts), hence the redirects.

**Alternatives rejected.** *Keep the names, rely on a check* - the mismatch would keep recurring.

**Caveat.** A local `quarto render` on Windows writes the alias `01_Intro.html` and the page
`01_intro.html` to the same file; renders happen only in CI (Linux), where both exist.

**What would change this.** Rendering locally on Windows becoming part of the workflow.

---

## #47 - The name inventor keeps K=3 and the embedding model, although K=4 and a plain one-hot MLP score better

**Date:** 2026-09-28 · **Status:** active, revisited 2026-09-30: after the `^`/`.` split (#54) the K ranking changed - K=4 1.663, K=5 1.658, K=6 1.675, K=8 1.682 vs K=3 1.671, with seed noise now 0.007 - so no K beats K=3 by more than ~2 noise floors; the plain MLP still wins (1.646) and h=32 now edges the base (1.655). The keep-K=3-and-embedding call stands, on weaker "better K" evidence than recorded below.

**Decision.** Section 9 of `ml/11_neural_networks/47_name_inventor_solution.ipynb` now trains
K in {1, 2, 3, 4, 5, 6, 8}, h in {32, 128, 512} and a plain one-hot MLP (10 trainings). The base
config (embedding, K=3, d=8, h=128) stays the final model, and the notebook says openly that it
is not the validation-loss winner.

**Why.** Best val loss at seed 509: K=1 1.904, K=2 1.721, K=3 1.673, K=4 1.657, K=5 1.673,
K=6 1.657, K=8 1.661; plain one-hot MLP (K=3, 20,135 weights) 1.644; noise floor 0.002 (three
seeds of the base config). Pilot reruns at seeds 510/511 confirmed both wins (K=4 1.655 /
1.663; plain 1.649 / 1.640). But the gaps are ~1% (K) and ~2% (plain) of the loss, against
0.231 gained from K=1 to K=3. K=3 is the smallest window that sees the «-յան» suffix
(P(stop) after ն / ան / յան = 74% / 83% / 99%), and the embedding model is what the notebook
teaches, what every LM uses, and what bonus 13 inspects. This corrects #44's reading ("K=5 ties
K=3, more context bought nothing"), which was an artifact of testing only K=5.

**Alternatives rejected.** *Switch the base to K=4* - rewrites every K=3 argument, diagram and
walkthrough for a 1% gain. *Switch to the plain MLP* - loses the embedding table, the Bengio
lineage and bonus 13; its edge comes from a 39-letter alphabet where one-hots are cheap.

**What would change this.** A much larger name list where these gaps grow past a few percent,
or a version of the practical whose point is model selection.

---

## #46 - The name inventor uses one `.` token for padding and end-of-name, and out-of-alphabet input raises

**Date:** 2026-09-28 · **Status:** superseded by #54 for the token part (`^` start, `.` end); the out-of-alphabet rule is still active

**Decision.** `.` (code 0) stays both the start padding and the end-of-name answer. A new
`encode()` lowercases its input and raises `ValueError` on any character outside the 38-letter
alphabet (e.g. ը); steering prefixes and all hand-written contexts go through it.

**Why.** The two roles never collide - checked in the notebook: `.` is the answer exactly 551
times (once per training name) and appears in contexts only as leading padding, in all 5,208
windows. A separate padding token would be a 40th class that is never correct, and would spread
"uniform guessing" over a character that cannot occur. ը never occurs in the 689 surnames;
dropping it silently would steer with a different prefix than the one typed.

**Alternatives rejected.** *Separate PAD / EOS tokens* - what LLMs do, because they batch texts
of different lengths and mark document boundaries; neither happens here. *Add ը to the
vocabulary* - an untrained random row the model never learned to read. *An `<unk>` token* -
maps every unknown letter to one meaningless code, silently.

**What would change this.** Variable-length batching (an RNN or transformer version of the
practical) - then a real padding token. A multi-script or user-facing generator - then a
byte-level vocabulary.

---

## #45 - The `youtube-reference` skill moves to user-global; this repo keeps only its overrides

**Date:** 2026-09-28 · **Status:** active (instructor's call)

**Decision.** The skill and its three scripts move from `.claude/skills/youtube-reference/` to
`~/.claude/skills/youtube-reference/` (backed up in the notes repo under
`.claude/global_skills/`). The course-specific rules it carried move into the `CONVENTIONS.md`
section "Borrowed video material", which the skill's new step 0 reads before fetching.

**Why.** The instructor wants the same video flow in other projects. About half the old skill was
course policy (`ml/<chapter>/` storage, `slide-style`, `% Provenance:` blocks, the `ma` venv), which
would have been wrong advice anywhere else. The move also dropped a stale rule (the "legacy L14/L15
vs `dl_*`" deck split - no L14/L15 files exist any more) and fixed the contact-sheet snippet, which
wrote to `$CLAUDE_JOB_DIR/tmp`: that variable is unset, so it silently landed in Git Bash `/tmp`,
the exact trap the skill's own gotchas warn about.

**Alternatives rejected.** *Copy, keep both* - two same-named skills drift apart and only one
wins when invoked. *Global skill plus a same-named project overlay skill* - same shadowing problem;
a doc section that the skill reads is simpler and is already where the storage convention lived.

**What would change this.** A second repo that needs its own long list of overrides - then the
override mechanism may deserve a dedicated file per repo instead of a `CONVENTIONS.md` section.

---

## #44 - The name-inventor comparison shrinks to K x h with a measured noise floor; torch runs on one thread

**Date:** 2026-09-26 · **Status:** revisited 2026-09-28 by #47 (K range widened to 1-8, plain one-hot MLP added; "K=5 ties K=3" did not generalize)

**Decision.** Section 9 of `ml/11_neural_networks/47_name_inventor_solution.ipynb` varies only
the context K in {1, 2, 3, 5} and the hidden size h in {32, 128, 512} (6 trainings; it was
K/d/h/lr in 8), retrains the base config with two more seeds to print a noise floor, and keeps
the base config (K=3, d=8, h=128) as the final model instead of retraining the leaderboard
winner. The notebook calls `torch.set_num_threads(1)`.

**Why.** The instructor asked for a smaller demo comparison. K stays because the notebook now
argues *why* K=3 from the data (P(stop) after ն / ան / յան = 74% / 83% / 99%; validation
windows with a never-seen context 0% / 3.6% / 16.5% / 44.7% at K = 1 / 2 / 3 / 5), and the
comparison is the empirical check: K=1 1.904 (bigram 1.948), K=2 1.721, K=3 1.673, K=5 1.673.
The old leaderboard's winner (lr=1e-3, 1.670) beat the base (1.673) by 0.003, while three
seeds of one config spread by 0.002 (1.673 / 1.672 / 1.674) - that "winner" was noise and had
also peaked on the last epoch of its budget. Threads: measured 66 ms/epoch on one thread vs
130 ms with torch's default 4 on the instructor laptop; under background load, 4-thread
100-epoch runs took 60-110 s against 10.6 s for 150 epochs single-threaded.

**Alternatives rejected.** *Keep all four knobs* - d and lr add nothing the K and h charts do
not already show, and lr is [44]'s topic. *A real `wandb.sweep` agent* - more machinery than a
demo needs; the markdown points to it. *Auto-select the leaderboard winner* - selects noise.

**What would change this.** A much larger name list (thousands), where the knobs stop tying
and a real sweep has something to find; or a model big enough that threading pays off again.

---

## #43 - The name-inventor notebook draws with plotly and maps the embeddings with UMAP, not PCA

**Date:** 2026-09-26 · **Status:** active (instructor's call)

**Decision.** Every figure in `47_name_inventor_solution.ipynb` is plotly: the bigram count
heatmap, the learning curves, the loss ladder, the leaderboard, temperature small multiples,
the memorization chart (two stacked panels, not the old twin-axis plot) and the embedding map.
The 2-D embedding map uses UMAP (`n_neighbors=8`, cosine, seed 509) instead of PCA.

**Why.** The instructor asked for plotly and for UMAP. Hover earns its keep on a 39 x 39 count
table and a 39-letter map. The twin-axis memorization plot went because two y-scales on one
chart invite misreading.

**Costs accepted, measured.** UMAP is slow here: in the pilot its first import took 150 s and
the first fit of 39 points 78 s (numba compiling), and the notebook cell takes ~166 s. This
reverses the notebook's earlier reasoning (PCA because UMAP "costs minutes"), which was right
about the cost. Plotly output is stored as `application/vnd.plotly.v1+json` (~10-40 KB per
figure; the notebook is ~300 KB): it renders in JupyterLab and VS Code, but **GitHub's notebook
preview - the "view on GitHub" link on the chapter page - shows the figures blank**.

**Alternatives rejected.** *matplotlib* (the previous version) - static, renders on GitHub.
*PCA* - instant and linear, what the notebook had.

**What would change this.** If students mostly read the notebook on GitHub, add a static PNG
fallback (plotly's `png` renderer needs kaleido) or render an HTML copy. If the UMAP wait hurts
in class, run that cell before the lecture or return to PCA.

---

## #42 - ch19 causal tracing corrupts with 2x the embedding noise and restores a 3-layer window

**Date:** 2026-09-24 · **Status:** active

**Decision.** `facts_tracing.py` adds Gaussian noise of **2x** the typical embedding size to the
subject tokens (the ROME paper uses 3x) and restores MLP/attention outputs over a **window of 3
layers** centred on the restored one, 3 noise draws per fact. The deck says so on its own frame
("The noise is a choice") with the measured table, so students see that the picture depends on it.

**Why.** Measured on the Jordan prompt (`results/facts_tracing.json`, `noise_check_jordan`):

| noise | P(basketball) left | stream at " Jordan" L1 / L4 / L8 | MLPs L0-2 | attention L9-11 at "of" |
|---|---|---|---|---|
| 1x | 0.202 | 85% / 81% / 63% | 91% | 67% |
| 2x | 0.041 | 54% / 59% / 37% | 70% | 58% |
| 3x | 0.010 | 39% / 23% / 21% | 20% | 36% |

At 3x GPT-2 small loses the sentence entirely and no single restore brings much back - the picture
goes blank. At 1x half the answer survives the corruption, so there is little to restore. 2x is
the smallest noise that removes the fact (0.60 -> 0.028 averaged over the 13 known facts) while
leaving the localisation visible. Single-layer restores were too weak on this small model for the
MLP site to show at all.

**Alternatives rejected.** *The paper's 3x* - washes the picture out on a 124M model (table).
*Swapping the subject for another name (clean-vs-corrupt patching, as in the core deck)* - needs a
second fact of the same token length per subject; noise needs none and is what the literature
calls causal tracing. *Single-layer restore* - too weak, see above.

**What would change this.** Moving the deck to a larger model (GPT-2 XL, GPT-J) - then use the
paper's 3x and window 10 and redraw.

---

## #41 - ch19 add-on heavy runs go to a Colab GPU; figures stay CPU-drawable from JSON

**Date:** 2026-09-24 · **Status:** active · **Revisits** #36 ("everything stays CPU-reproducible")

**Decision.** The five heavy ch19 add-on scripts (`facts_tracing.py`, `facts_rome.py`,
`vision_features.py`, `vision_attribution.py`, `diffing_finetune.py`) pick `cuda` when present
(`mi_common.pick_device`) and were run on a Colab T4 through the `colab` CLI in WSL. Every script
keeps a `--plot-only` path that redraws its figures on CPU from `results/*.json`, so rebuilding a
deck never needs a GPU. Core decks and the circuits add-on still run end to end on CPU.

**Why.** Running causal tracing locally took ~4.5 min per fact before batching; with feature
visualization and fine-tuning queued behind it the laptop sat at 100% CPU / 97% RAM and the
instructor asked (2026-09-24, just after midnight) to stop local heavy runs and use the Colab CLI instead.

**Alternatives rejected.** *Keep grinding on CPU at low priority* - tried; the machine stayed
unusable. *Shrink the experiments to fit the CPU* (fewer facts, fewer feature-viz steps) - the
13-fact average and the 512-step feature images are what make the figures trustworthy. *RunPod* -
paid; Colab free tier was enough.

**What would change this.** If a script's `--plot-only` path ever needs the model (it must not),
fix the script. If Colab access is lost, the JSONs in `results/` are the artifact of record - the
decks rebuild without rerunning anything.

---

## #40 - The RNN chapter gets one CPU-light practical, merging the two June homework designs

**Date:** 2026-09-23 · **Status:** superseded by #96 (2026-10-24) · **Reverses** the "No homework this chapter" lock in
`ml/ch7_rnn/RNN_CHAPTER_PLAN.md` (2026-07-13)

**Decision.** `ml/ch7_rnn/xx_rnn_memory_solution.ipynb` (+ the derived task version
`xx_rnn_memory.ipynb`), built by `py_src/build_rnn_practical_nb.py` and
`py_src/build_rnn_practical_tasks.py`. Four parts, each measuring one lecture claim: (1) the RNN
step by hand, reproducing L20's slide numbers and `nn.RNN`; (2) autograd confirming lambda^T and a
real RNN's fading sensitivity; (3) a first-token-recall race, vanilla RNN vs LSTM with the forget
gate half-shut vs open; (4) a char-GRU on the ch11 surnames, same split, compared position by
position with the ch11 window MLP. LSTM/GRU stay black boxes. ~70-140 s on 2 CPU threads.

**Why.** The instructor asked for an RNN practical on 2026-09-22 (answered "Build an RNN
practical" when asked). The June `RNN_BLOCK_DESIGN.md` had already specified the two halves (HW1
"build an RNN, watch the gradient vanish, vanilla fails long / LSTM succeeds"; HW2 "char-level
model on Armenian names"); merging them avoids a second notebook. Measured before writing the
prose (scratchpad, 2026-09-23): GRU 1.605 vs MLP K=3 1.673 nats/char; the recall race at T=40 is
100% (open gate, 100 steps) vs 26% / 25% (RNN, half-shut LSTM, 800 steps).

**Alternatives rejected.** *A char-RNN that writes Armenian text* - duplicates the ch8 SAE
homework's Part 0 ("train a tiny RNN that spells") and needs a corpus the July scope change
declined. *Two notebooks (HW1 + HW2 as designed)* - more to maintain for the same four lessons.
*Colab/GPU* - unnecessary; every run is seconds on CPU.

**What would change this.** If Part 3's race stops separating the runners on another machine or
PyTorch version (it is single-seed by design; the notebook invites a `seed=510` rerun), move it to
2 seeds like the deck figure. If the practical is assigned as homework rather than run in class,
rename to the `NN_HW1_` scheme on delivery.

---

## #39 - L21's "Does it work?" frame now shows a measured run - reopening the July "no real training runs" scope

**Date:** 2026-09-23 · **Status:** active · **Reopens** the 2026-07-13 instructor scope change
logged in `ml/ch7_rnn/L21_DECISIONS.md` for this one frame

**Decision.** The frame embeds `fig/memory_highway.pdf` from `py_src/memory_highway.py` ->
`results/memory_highway.json`: (left) sensitivity of the final state to the input k steps back
at initialisation, RNN vs LSTM with forget-gate bias 0 / 1 / 3; (right) first-token-recall
accuracy vs T for RNN, LSTM bias 0, LSTM bias 3, 2 seeds, <=1500 steps each. The old
`gradient_flow_comparison.pdf` stays on disk, unembedded.

**Why - the new evidence.** The July quick run showed *no* LSTM advantage and the frame said so
honestly, so the slide asked "does it work?" and could not answer it. L21_DECISIONS.md's own open
question #2 asked whether a clearer illustration would be better. The new measurement explains
the old null result instead of hiding it: PyTorch starts the forget gate half-shut (bias ~0), and
such an LSTM forgets as fast as a vanilla RNN (40 steps back: RNN 7.6e-11, LSTM bias 0 2.7e-9,
bias 3 3.7e-2). Cost: ~15 min on 2 CPU threads, one-off, checkpointed per run.

**Alternatives rejected.** *A purely schematic figure* - allowed by the July message, but the
course's line is "measured, not asserted", and the schematic cannot teach the forget-bias point.
*Tuning the old run until it flatters* - explicitly ruled out in July, rightly.

**What would change this.** If the instructor re-affirms "no training runs in L21", revert the
one `\includegraphics` line and drop the new frames; the practical (#40) carries the same lesson.

---

## #38 - L16's colour section collapses to one recap frame, deferring to deck [33]

**Date:** 2026-09-22 · **Status:** active · Resolves the `DEFERRED_TODO.md` item "ch6 CNN - trim
L16's colour section now that deck 33 exists" (parked 2026-08-20)

**Decision.** L16's three frames "How your eye sees color", "A pixel is three numbers" and "Three
numbers, but which three?" become one frame, "Color, recalled from [33]", keeping only what the
CNN lecture needs (a colour photo is a 3 x H x W stack = input channels). The figures and their
`py_src/` scripts stay on disk; the originals are recoverable with `git show 6f0f7cd:...`.

**Why.** [33] Color Spaces was delivered on 2026-08-20 and teaches cones, RGB and HSV in depth.
The DEFERRED entry said to decide "when the CNN chapter is next touched"; the pre-delivery pass
of 2026-09-22 was that moment. The Sonnet student review of the new L16 judged the one-slide recap
"enough, and well-placed" for material a month old. HW1b's pointer to the HSV frame was moved to
[33] in the same pass.

**Alternatives rejected.** *Keep all three frames* (the "L16 stays self-contained" argument) -
costs a CNN session three frames of re-teaching. *Delete with no recap* - loses the bridge from
"three stacked grids" to input channels, which Section 4 needs.

**What would change this.** If L16 is ever taught without [33] before it (another course, a
reordered schedule), restore the three frames from git.

---

## #37 - ch19 decks drop the L45-L47 names for `xx_` names until delivery

**Date:** 2026-09-22 · **Status:** superseded by #90 (2026-10-17) · **Supersedes #13**

**Decision.** The three v1 mech-interp decks are renamed `L45_opening_the_box` ->
`xx_opening_the_box`, `L46_does_it_actually_do_that` -> `xx_does_it_actually_do_that`,
`L47_features` -> `xx_features`; the five new decks of the extension (#36) are `xx_` too. Each gets
its `NN_` delivery number when taught, like every other delivered deck.

**Why - the new evidence that reopens #13.** #13 kept L-numbers as build-order ids and said the
chapter would only be renumbered as part of a general renumbering. That renumbering has started
piecemeal: on 2026-09-21 the ch11 decks were renamed to their delivery numbers `44_optimization`
and `45_optimization_init_activations`. "L45" and "45" now name two different lectures, and
`CONVENTIONS.md` already calls L-prefixes legacy. Adding five decks to a chapter whose order is
not settled (#36: "build it all, decide later") also makes any fixed number wrong on arrival.

**Alternatives rejected.** *Keep L45-L47 and number the new decks L48-L52* - extends a scheme the
repo is moving away from, and the numbers would imply an order that #36 deliberately leaves open.
*Assign delivery numbers now* - the schedule slot is not decided (`ml/00_plan.md`).

**What would change this.** Nothing short of a repo-wide naming rule change; on delivery each
deck is renamed to `NN_topic` per `CONVENTIONS.md`.

---

## #36 - ch19 grows from 3 decks to 8: four core decks plus four droppable add-ons

**Date:** 2026-09-22 · **Status:** active · revisited 2026-09-24 (#41: heavy add-on runs moved to Colab)

**Decision.** Mechanistic interpretability becomes an 8-deck chapter: a new **intro** deck plus the
three v1 decks (revised to be easier) form a complete 4-session **core**; four new **add-on**
decks cover the gaps found in v1 - vision interpretability (saliency, integrated gradients,
feature visualization, curve detectors), transformer circuits read off the weights (QK/OV,
composition), where facts live (MLPs, causal tracing, ROME-style editing), and personas and model
diffing. Each add-on depends only on core decks before it, so any subset can be dropped at
scheduling time. Models: GPT-2 small (CPU) for language, TransformerLens `attn-only-1l/2l` for the
circuits deck, torchvision ResNet-18 for vision, and a GPT-2 small fine-tuned here as the diffing
model organism. Spec and build log: `ml/ch19_mech_interp/EXTENSION_PLAN.md`.

**Why.** Instructor's ask (2026-09-22): extend the LMU-based interpretability material to mech
interp, make it easier with more examples, fill gaps, add an intro. The survey found LMU has no
mech interp at all (upstream checked), and ch19 v1 had one hard running example (IOI), no toy
network, no weights-based circuits, almost no MLPs, no vision and nothing from 2025-26 on
personas/diffing. All choices in the interview table of the spec were the instructor's, including
"build everything, decide later what to teach" - which is what forces the core + add-on shape.

**Alternatives rejected.** *LMU-style short chunks* - offered, instructor chose house decks.
*One linear 8-deck chapter* - less recap per deck, but dropping a deck later would break callbacks
downstream. *A bigger model (Gemma-2-2B on Colab)* for real SAE and attribution-graph figures -
declined; everything stays CPU-reproducible. *Papers-only diffing* - declined in favour of a model
organism with known ground truth.

**What would change this.** When the schedule is set: any add-on that does not get a session is
dropped from the qmd, not deleted. If a build-risk gate fails (spec table G1-G7), that section is
redesigned around what was measured.

---

## #35 - The ch6 barcode project ships as one walkthrough notebook, decoding EAN-13 from scratch

**Date:** 2026-09-06 · **Status:** active

**Decision.** New standalone practical `ml/ch6_cnn/project_barcode.ipynb` (instructor-chosen
format: single reference walkthrough, no student/TODO version; instructor-chosen placement:
standalone project in ch6, not HW1d). Scope, per the instructor's ask: EAN-13 bars-to-digits
decoding, check-digit validation, gradient-based orientation detection, and localization -
everything explained step by step, OpenCV allowed (contrast with HW1b/HW1c where cv2 was
banned). Test data: self-generated synthetic barcodes (own encoder, perfect ground truth,
staged degradations) plus 6 real product photos from Wikimedia Commons committed under
`data/barcode/` (downscaled). All prose numbers were measured in scratch scripts BEFORE the
notebook was written (per the write-after-measuring rule, `_learnings/2026-08-13-2015`).

**Why.** The chapter thesis needed a counterweight: HW1c shows hand-designed filters failing on
organic data; the barcode is the opposite pole - a pattern DESIGNED for machine reading, where
classical CV is the right tool and no training is needed. Key measured facts driving the
notebook's arc: adaptive thresholding fixes uneven light (0->30/30) but breaks the noise cases
global thresholding handled (30->0/30), so the pipeline is a checksum-gated cascade; a sliding
59-run window fixes quiet-zone speckle (1/30 -> 30/30 on ramp+noise); band-averaging crushes
noise (sigma=120: 30/30); blur ~ module width is fatal at 3 px modules (0/30) but trivial at
6 px (30/30) - resolution beats cleverness; the classic |gx|-|gy| localizer is accidentally
rotation-symmetric (convertScaleAbs takes abs) yet dies near 45 deg (7/15) while the
structure-tensor coherence localizer is rotation-proof (40/40); end-to-end 5/6 real photos vs
3/6 for cv2.barcode.BarcodeDetector on the same six. The one failure (barcode wrapped around
the bottle's curved side) and one caught false positive (checksum passes ~1 in 10 garbage;
killed by a min-3-vote gate) are kept in the notebook as the honest-failure act. Reviewed
2026-09-06: an inline factual pass (4 fixes, e.g. the cv2.barcode WeChat attribution was
wrong) plus one adversarial Sonnet subagent that independently re-derived the math (0
mismatches) and flagged 9 findings; all but one applied (declined: empirically printing
derivable arithmetic like sqrt(15)), notebook re-executed, all numbers stable.

**Alternatives rejected.** HW1d naming (instructor picked standalone-project naming); a
student+solution pair (double build cost, and the ask was explicitly a walkthrough);
python-barcode / treepoem for generating test images (writing the encoder ourselves IS the
lesson on EAN-13 structure and gives exact ground truth); synthetic-only data (no real-photo
payoff); UPC-A (EAN-13 is its superset, has the parity-encoded 13th digit story, and 485 =
Armenia's GS1 prefix).

**What would change this.** If students need a task version, derive one by stripping solution
cells (the walkthrough was written with clean per-step sections to make that split cheap). If
the 6 photos bloat the repo, re-point the loader at the Commons URLs (kept in the notebook).

---

## #34 - opencv-python pinned at 4.11.0.86 in ma; 5.x forbidden while numpy is 1.26

**Date:** 2026-09-06 · **Status:** active

**Decision.** `ma` gets `opencv-python==4.11.0.86` (for the ch6 barcode project). opencv-python
5.0.0.93 is NOT allowed: installing it silently upgraded the shared venv's numpy 1.26.4 ->
2.4.6, which risks breaking every compiled dependency in this repo (scipy 1.13.1, sklearn
1.7.1, matplotlib all built/tested against numpy 1.x here). Rolled back immediately;
cv2 4.11 + numpy 1.26.4 verified importing side by side.

**Why.** The shared venv serves ~30 notebooks and dozens of figure scripts; a silent numpy
major bump is exactly the "fresh sync pulls a breaking major" failure the pin-exact-versions
rule exists for.

**Alternatives rejected.** opencv-python 5.0 with numpy 2.x (would mean revalidating the whole
repo for one chapter's practical); a separate venv just for cv2 (violates the one-`ma`-venv
convention).

**What would change this.** A deliberate, repo-wide numpy 2.x migration - do it as its own
tested change, never as a side effect of installing something else.

---

## #33 - Project 3's reference walkthrough runs on an own web-fetched demo set, not imagenette

**Date:** 2026-09-05 · **Status:** active

**Decision.** 37_image_clusters_solution.ipynb (the Project 3 "Build your own Google Photos"
reference) was rebuilt on data/demo_photos/: 92 Wikimedia Commons photos in 11 categories
(instructor's 5: Khustup, shawarma, cheese, potato, folk dance; plus duduk, Sevan, khachkar,
pomegranate, Cascade; plus khorovats planted as a deliberately-unseparable trap). Fetched by
py_src/fetch_project_demo_images.py, manually curated off contact sheets (132 -> 92; logos,
maps, archival b/w, dupes dropped; _sources.json maps each file to its Commons title), then
embedded with the SAME given scripts students use (embed_my_photos.py -> demo_photos_clip.npz).
The notebook gained a CLIP multimodality playground (instructor request): text-to-photo search,
image-minus-image ~ text arithmetic, photo+word retrieval, before any clustering.

**Why.** The reference should mirror the student experience (own folder through the given
tooling), and imagenette's 10 clean classes hid the interesting failure modes. Measured before
writing (per the write-after-measuring rule): pixels ARI 0.063 vs embeddings 0.647 (k=11);
silhouette prefers k=7 (0.253) over the true 11 (0.243) because the trap works - k-means fuses
all 10 khorovats with 8/9 shawarma (centroid cosine 0.897, the #1 pair); mean(sevan) -
mean(khustup) -> "sea, lake, water" and mean(shawarma) - mean(khorovats) -> "lavash, sandwich,
wrap"; zero-shot naming 97.8% with sentence prompts vs 65% bare words. All numbers printed by
the executed notebook match the pre-registered measurements.

**Alternatives rejected.** Keeping imagenette (too clean, no multimodal story on our terms, and
"instead of imagenet" was the explicit instruction); students' own genres like memes/screenshots
(not reproducible as a committed dataset); a new notebook file alongside the old one (two
near-identical walkthroughs to maintain; git history keeps the imagenette version).

**What would change this.** If the ~20 MB data/demo_photos/ folder proves too heavy for the
repo, keep only demo_photos_clip.npz (0.5 MB) + fetch script committed and drop the raw JPEGs;
thumbnails inside the npz are enough to re-render every figure except the 12-photo sample grid.

---

## #32 - The ch10 live practical is "genes mirror geography" on 1000 Genomes chr22

**Date:** 2026-09-03 · **Status:** active

**Decision.** The instructor-conducted ch10 practical (not homework - the assigned homework is
Project 3, the CLIP photo map) reproduces the Novembre et al. (2008, Nature) "genes mirror
geography" result on open data: PCA of raw genotype counts from 1000 Genomes phase 3,
chromosome 22 only (2,504 people, 26 populations). Instructor chose it over two lower-prep
alternatives (eigen-patches / "PCA invented JPEG" on the Saryan painting; LSA semantic search
over Armenian Wikipedia) for wow factor and because every step exercises lecture 36's frames:
curse of dimensionality, the scaling decision (Patterson allele-frequency scaling), variance =
structure, out-of-sample projection. Armenian samples are explicitly optional ("its fine if no
armenians in the data") - the Human Origins merge is parked, and the AJHG 2024 Armenian-PCA
figure can close the session with attribution if wanted.

**Honesty constraint baked in.** The exact Novembre figure cannot be reproduced from open data -
POPRES (their dataset: 1,387 Europeans at country resolution, ~197k SNPs after QC from a 500k chip) is dbGaP controlled-access. The
open-data version shows (a) continental structure worldwide and (b) the coarse European gradient
across 1000G's five EUR populations (FIN/CEU/GBR/IBS/TSI). Per the write-after-measuring rule
(_learnings 2026-08-13-2015) and the LFW precedent (#21), py_src/non_essential/
validate_genes_geography.py measures the story (EVR, silhouette, k-means ARI, per-pop medians)
BEFORE the practical notebook is written; the practical is built only on what the validation
shows.

**Data mechanics.** py_src/fetch_1000g_genotypes.py streams the ~205 MB chr22 VCF (URL
HEAD-verified 2026-09-03; v5a does not exist, v5b does) plus the sample panel from the EBI FTP,
keeps biallelic SNPs with 0.05 <= AF <= 0.95, every 6th passing variant, and commits
data/genomes_1000g_chr22.npz (int8, numpy-only for students). Genotype parse fails loudly on
any unexpected genotype string rather than imputing.

**Alternatives rejected.** *Whole-genome or multi-chromosome* - chr22 alone carries the
structure and keeps the download and the committed npz small. *scikit-allel / plink tooling* -
a pure-python streaming parse keeps the fetch script dependency-free and readable as course
material. *POPRES application* - controlled access, weeks of lead time, and the course does not
need country-level Europe to make the point.

**Validation outcome (2026-09-03, same day).** The pre-registered condition fired. Measured on
the committed 16k npz vs a full-density 97k scratch matrix (EUR subset, Patterson scaling,
monomorphic-in-subset SNPs dropped): silhouette over the five EUR populations on PC1-2 is 0.012
vs 0.014, and the IBS-TSI median separation is 0.06 vs 0.15 within-pop-std units - the ratio
grew by exactly sqrt(6), as signal-averaging predicts, and is still invisible on a projector.
So: the worldwide panel leads (it is textbook - silhouette 0.588, k-means ARI 0.87), the
within-Europe beat is FIN-vs-mainland only, the Novembre Figure 1 (free PMC copy, attributed)
closes as "country-level sampling + ~197k QC'd chip SNPs buys THIS", and the committed npz
stays at 16k / 6.0 MB - the 6x bigger matrix buys nothing visible, so no instructor-side large
matrix either. The sqrt(m) scaling of separation is itself now a planned teaching beat.

**What would change this.** If validation shows the EUR-only panel is too weak to read on a
projector (five populations may just blob), the practical leads with the worldwide panel and
the Novembre figure is shown as the borrowed "with ~197k QC'd chip SNPs and country-level
sampling you get THIS" closer. If the committed npz exceeds ~20 MB, raise KEEP_EVERY and regenerate.

---

## #31 - Ch10 review round 2 applied; UMAP deck stops overselling the repulsion-term story

**Date:** 2026-09-02 · **Status:** active

**Decision.** A second content review of `35_dimensionality_reduction.tex` / `36_umap.tex` was
applied in full, together with four instructor-requested pedagogy additions (why maximize
variance; covariance-matrix refresher; what "linear" means; SVD factor anatomy). The one
substantive content change: **36_umap no longer claims UMAP's extra global structure comes from
the repulsion term alone.** A new "Where does the layout start?" frame teaches the spectral
(Laplacian-eigenmaps) initialization and carries an honesty box: Kobak & Linderman (2021, Nature
Biotechnology) showed much of UMAP's measured global-structure advantage over t-SNE disappears
when both methods get an informative start, and sklearn's t-SNE has defaulted to PCA init since
v1.2 (both facts web-verified 2026-09-02). The loss-frame payoff box and the recap were softened
to "part of the story" accordingly.

**Why.** The repulsion-term narrative is the UMAP paper's own framing and is pedagogically clean,
but presenting it as settled would leave students with a claim the literature has specifically
tested and largely overturned. The deck's own theme is "which parts of the picture are you
allowed to believe" - it cannot itself oversell.

**Also in this pass** (deck 35): three new frames (why-variance with a projected |A-B| = 12.6 vs
0.7 demonstration; covariance refresher with the Var(Xw) = w'Sigma w identity; linearity via a
grid that a matrix cannot bend), an annotated SVD block diagram, an eigen-garments frame (PC1
29%, PC2 18%, sets up Project 1), a "New points?" column in the decision table (t-SNE has no
out-of-sample map), the L13b/L13c stale references the 2026-08-16 renumber sweep missed, the
SLIDE_STYLE.md acronym check finally run mechanically (t-SNE, UMAP, LSA, EVR, DR were all
unexpanded), and one-liners: elbow callback, PCA-inside-the-pipeline leakage note, crowding
problem explained, LDA/Fisherfaces pointer to Project 2.

**Alternatives rejected.** *Footnote-only for the init caveat* - rejected: the initialization is
part of the mechanism (the deck otherwise never says where SGD starts), so it earns a frame, not
an apology. *Reopening the 2x2 characteristic-polynomial by-hand example* - stays closed per the
2026-08-16 decision; the linear-algebra course covers it.

**What would change this.** If delivery shows the honesty box confuses more than it clarifies,
demote it to a spoken remark and keep only the spectral-init frame. Review details:
`ml/10_dimensionality_reduction/REVIEW.md`, round-2 section.

---

## #30 - The photo-grouping project moves from clustering to dimensionality reduction

**Date:** 2026-08-27 · **Status:** active · **Supersedes the placement in #17**

**Decision.** `34_image_clusters_solution.ipynb` moves out of `ml/09_clustering/` and becomes
`ml/10_dimensionality_reduction/37_image_clusters_solution.ipynb` (Project 3 of that chapter),
taking `imagenette_clip.npz`, `embed_images_clip.py` and its five `out/` artifacts with it. The
number changes from 34 to 37 because the prefix is the practical-session number and 37 is ch10's,
shared with `37_eigenfaces_solution.ipynb`.

**Why.** The project's actual subject is **representation**, not partitioning: its headline
measurement is k-means scoring ARI 0.048 on raw pixels against 0.939 on CLIP embeddings, with the
algorithm held fixed. That is a dimensionality-reduction argument. It also fits ch10's existing
material - `py_src/dimred_demos.py` was already reaching across chapters into
`ml/09_clustering/data/imagenette_clip.npz` for its 512-d demo, which the move removes - and its
task 5 (project 512 dimensions to 2 for an interactive map) is a DR exercise sitting in a
clustering chapter. Ch09 was also carrying four projects against ch10's two.

**Alternatives rejected.** Leaving it and cross-linking from ch10 - rejected because the
cross-chapter data reference was already awkward and the chapter balance was wrong. Duplicating it
in both - rejected outright; two copies of a notebook diverge.

**What would change this.** If ch10 runs long in delivery, this is the project to cut first: it is
the only one of the three whose lesson is also made elsewhere (ch09's Sevan practical makes the
representation argument too, on features rather than embeddings).

**Follow-on edits.** Resource lists in both chapter qmds; `dimred_demos.py` CLIP path; the
photo-grouping comment in `ml/09_clustering/py_src/color_histogram.py`; the Aug 21 row of
`ml/00_plan.md`; and the ch10 page title, which still said "06 Dimensionality Reduction".

---

## #29 - The land-cover practical drops its GMM act; DBSCAN carries section 4 alone

**Date:** 2026-08-26 · **Status:** active

**Decision.** Cut the Gaussian-mixture half of `34_land_cover_solution.ipynb` at the instructor's
request: the soft-assignment fit, the max-responsibility confidence map, the k-means-vs-GMM ARI
comparison, and the closing "the mixture model knew" reveal. Section 4 is now DBSCAN alone,
reframed as "an honest failure". The conclusion table lost its *soft assignment* row and its
*k-means assumptions* row, the latter having had no remaining evidence once the GMM comparison
went.

**Why.** Instructor's call on session length. The notebook had grown past a 90-minute slot, and
Act 0 gained substantial new material the same day (provenance, per-band physics, reflectance,
and the ground-truth reveal), which had to come from somewhere.

**Alternatives rejected.** Keeping GMM and cutting the DBSCAN act instead - rejected because
DBSCAN is the only place in the practical where an algorithm from the deck is shown *failing* for
a stateable reason, and that is the harder lesson to get elsewhere. Trimming both to half length -
rejected as leaving two thin acts rather than one solid one.

**What would change this.** If the session runs short in delivery, or if the clustering deck's
GMM/EM section needs a practical anchor it currently lacks. The act was good and is recoverable
verbatim from commit `684b4cf`; `34_land_cover_OUTLINE.md` records where it sat.

---

## #28 - Reflectance conversions are validated against physics, not taken from metadata

**Date:** 2026-08-26 · **Status:** active

**Decision.** `ml/09_clustering/py_src/fetch_sevan_scene.py` no longer trusts the `scale` and
`offset` advertised in a scene's STAC `raster:bands` metadata. A new `verify_reflectance()` checks
the advertised conversion against a physical invariant - **surface reflectance is a ratio of light
out to light in and cannot be negative** - drops the offset with a loud `log.warning` if applying
it drives more than 0.1 % of values below zero, and raises if neither variant is physical.

**Why.** The committed cube had been converted with `DN * scale + offset` where the metadata
advertised `offset = -0.1`. That is correct for a raw post-baseline-04.00 L2A product but wrong
for Element84's `sentinel-2-l2a` COGs, which are already baseline-harmonised. The offset was
applied twice. **60.04 % of the cube was negative**, open water sat at about -0.09 in all six
bands, and the error had been shipped and taught. Measured on the real cube, the new guard reads
60.04 % negative with the offset and 0.0000 % without - decisive either way.

The cost was not cosmetic. NDVI is computed after `np.clip(refl, 0, None)`, so red clipped to zero
over vegetation and NDVI saturated to **1.0** for tree cover and grassland alike, turning the
vegetation index into a water mask. That artifact produced the notebook's headline finding
("indices only, k=4, ARI 0.589, the best result in the notebook"). Corrected, the top three
feature sets tie at 0.483 / 0.482 / 0.479, and the deck's "scale first" rule - which the buggy
version had appeared to *refute* - comes out vindicated.

**Alternatives rejected.** Hardcoding `offset = 0.0` for this collection - rejected because it is
silently wrong for any genuinely unharmonised product a student might fetch with the same script,
and the qmd's bonus task invites exactly that. Asserting hard and refusing to run - rejected
because the correct action here is unambiguous and recoverable, so a warning plus the right answer
beats a crash. Leaving it and documenting the quirk - rejected: the notebook already *had* a
plausible-sounding explanation for the negative values, and that is precisely what stopped anyone
looking.

**What would change this.** If a future scene legitimately needs the offset, the guard applies it
automatically - it only intervenes when the result would be unphysical. If ESA or Element84 change
their harmonisation policy, the 0.1 % threshold is the knob. Revisit if the warning ever fires on
a product known to be unharmonised.

**See also.** `_learnings/2026-08-26-2145_reflectance-metadata-lied-and-honest-measurement-did-not-catch-it.md`
and `ml/09_clustering/34_land_cover_OUTLINE.md`, "What the rebuild found (2026-08-26)".

---

## #27 - A fourth ch09 project: the semantic tree of Armenian words

**Date:** 2026-08-21 · **Status:** active

**Decision.** New project `xx_semantic_tree` (🧀🧀🧀) in `ml/09_clustering/`: 108 Armenian words
and phrases across 12 semantic families, embedded with the instructor's own
`Metric-AI/armenian-text-embeddings-2-large`, clustered hierarchically and read as a dendrogram.
Dataset in `py_src/armenian_words.py`, embeddings pre-computed into `data/armenian_words.npz`
(563 KB) so students download nothing.

**Why a fourth project.** The existing three all ask *which representation wins* and all answer
it with pixels. This one fixes the representation and asks what else decides the clusters -
metric, linkage, and tokenizer. It is also the only project whose clusters can be **read**:
you cannot eyeball a pixel cluster, but `մայր, հայր, քույր, եղբայր` checks itself.

**The finding it is built around, measured not assumed.** `ձու` (egg) and `ձի` (horse) are the
**closest pair in the entire space** (0.505), closer than every planted synonym except one.
The cause is not spelling but a shared **subword token**: all of ձու/ձի/ձուկ/ձյուն tokenize as
`▁ձ` + suffix, while `ձեռք` is a single token `▁ձեռք` and sits 2.8× further away despite the
same first letter. Six such words - 6% of the vocabulary - cost **22% of the ARI**
(0.287 → 0.350 when removed). Phrase forms recover about half of that.

**Correction (2026-08-30).** Measured by true Euclidean distance rather than dendrogram merge
height (which is where the numbers above came from): `ձու`/`ձի` is the *second* closest pair in
the space at 0.505, behind the planted synonym `ուրախ`/`երջանիկ` at 0.490, and `ձեռք` sits
1.6× further from `ձի` (0.793), not 2.8× (that was the cophenetic height, 1.399). The 22% is the
ARI *lift* from removing the six words, 0.287 → 0.350. The notebook body already used the
corrected numbers; its conclusion, the qmd tasks, and the outline were brought into line.

**Related:** decision **#26** (Armenian glitch-token hunt) attacks the same phenomenon head-on
across 8 tokenizers. This project is where a student meets it as a *consequence* rather than a
subject; the two should cross-reference.

**Alternatives rejected.**
- *Bilingual hy+en "does meaning survive translation".* My original pitch; instructor chose
  Armenian-only and a dendrogram-first, structure-discovery shape instead.
- *Documents or sentences as leaves.* Unreadable on a tree; words plus short phrases keep the
  figure legible and make the words-vs-phrases comparison intrinsic.
- *The normalization trap as a bonus.* Does not exist by this route - the model returns
  unit-norm vectors through `sentence-transformers` regardless of the flag (std 0.0000).
  Replaced by an anisotropy/centering bonus.

**What would change this.** ARI is only 0.287 with 12 families, partly because the probes are
designed to damage it. If students read that as "embeddings do not work", merge `մարմին` and
`բնություն` into the other families and re-baseline.

---

## #26 - Armenian glitch token hunt: 8 tokenizers, wiki corpus, Gradio playground, ungated mirrors

**Date:** 2026-08-21 · **Status:** active

**Decision.** New standalone mini-project `ml/claude_projects/armenian_glitch_token_hunt/`
(intended for a later live-coding session): token-level analysis of Armenian across 8 tokenizers
(XLM-R deep dive + mBERT, GPT-2/cl100k/o200k via tiktoken, Llama 3, Gemma 2, Qwen 2.5), corpus =
`wikimedia/wikipedia` `20231101.hy` 20M-char sample with a 5M-char `en` baseline. Experiment
notebook writes JSONs to `out/`; `build_report.py` derives the HTML report; `tokenizer_app.py` is
a Gradio playground accepting any HF repo. All choices confirmed by the instructor in the kickoff
Q&A.

**Why.** Gradio: one file, HF tokenizers and tiktoken behind the same code path, colored spans
built in. Wikipedia: clean one-line streaming download, reproducible sample. Llama 3 / Gemma 2 go
through ungated mirrors (`Xenova/llama3-tokenizer`, `unsloth/gemma-2-9b`) because this machine has
no local HF token and the official repos are gated (verified: `whoami` raises
`LocalTokenNotFoundError`).

**Alternatives rejected.** Streamlit (more boilerplate for colored token spans) and static
HTML + transformers.js (no tiktoken support) for the app; OSCAR/CC-100 webtext as corpus
(messier, some mirrors gated - wiki gives cleaner headline numbers); official gated repos
(no local token).

**What would change this.** A live session wanting messier glitch material -> add an OSCAR `hy`
sample as a second corpus; local `hf auth login` -> swap mirrors for the official repos;
tiktokenizer-style UI polish mattering -> revisit the static-HTML option.

## #25 - The image-compression project grows to three cheeses and exercises both new decks

**Date:** 2026-08-21 · **Status:** active

**Decision.** `35_image_compression_solution.ipynb` gains four sections (11-14) and the qmd task
grows from 6 items to 10, moving 🧀🧀 → 🧀🧀🧀. The additions, one per assumption the original
task left unexamined:

1. **Gamma** (task 7) - the original clustered gamma-encoded values. A centroid is an *average*,
   and averaging encoded values does not average light, so every palette it produced was biased
   dark. Measured: at `k=2` the image loses **10.76%** of its light; clustering in linear light
   loses **0.00%**, and reconstruction error in linear light improves 9-36%.
2. **k-medoids** (task 8) - **0 of 8** k-means centroids are a colour that occurs anywhere in the
   image. Medoids are real pixels by construction, at a measured **+7.7%** reconstruction cost.
3. **Hierarchical nesting** (task 9) - k-means `k=8` is *not* a coarsening of its `k=16`
   (verified `False`); one Ward tree cut at 8/16/32 is (verified `True`, both levels).
4. **Density** (task 10) - DBSCAN swings from 14 clusters (51% noise) to 1 as `eps` moves by 5x,
   and noise pixels have no centroid, so the student must decide what colour to paint them.

**Why.** Three of the four are the only places where the new colour-spaces deck and the clustering
deck's non-k-means algorithms become *consequential* rather than decorative. The gamma one is the
strongest teaching move available here because it does not add a variant - it shows the solution
the students just wrote is measurably wrong, in a direction predicted by Jensen's inequality.

**Alternatives rejected** (all offered to the instructor, all declined for this pass):
- *Lab + ΔE as the error metric.* Strong on paper - the deck measured a 3.7x spread in perceived
  difference at fixed RGB distance - but kept as a bonus to hold the task's size down.
- *Floyd-Steinberg dithering.* Would close task 6's banding dead end. Bonus instead.
- *Bit-budget duel against 4:2:0 chroma subsampling.* Bonus instead.
- *GMM soft assignment.* Cut; overlaps dithering and adds a third palette variant.

**What would change this.** If the task starts taking students more than a session, the density
section (task 10) is the one to drop - it is the most interesting *negative* result but the least
transferable skill. If ΔE ever moves from bonus to core, drop k-medoids rather than adding an
eleventh task.

---

## #24 - A colour-spaces interlude becomes deck 33, and everything after it shifts by one

**Date:** 2026-08-20 · **Status:** active

**Decision.** New deck `ml/09_clustering/33_color_spaces.tex` (22 frames), sitting between the
clustering lecture and the image practicals. It covers what a pixel stores (cones, metamerism,
RGB), gamma/sRGB encoding, HSV and the circular-hue trap, grayscale conversion and its two
competing standards, and then Lab, YCbCr and colour histograms with a "which space when" table.
The three clustering practicals moved `33_*` → `34_*`, and the dimensionality-reduction chapter
moved `34`/`35`/`36` → `35`/`36`/`37`.

**Why.** Three places in the course already assumed this material and none taught it:
`32_clustering` ends by clustering pixels "in RGB space"; the image-compression practical has a
whole section comparing RGB against naive and cone-encoded HSV; and the photo-grouping practical's
first task asks students to cluster a colour histogram. The only colour-space content in the repo
sat in `ml/ch6_cnn/L16_cnn_foundations.tex` Section 1 - roughly three weeks later in the schedule
than the practicals that depend on it.

**What was copied rather than rebuilt.** `eye_cones.py`, `rgb_channels.py` and `hsv_space.py` were
copied from `ch6_cnn/py_src/` (instructor: copy, do not move - `L16` stays self-contained), then
re-pointed from skimage's astronaut to the Saryan painting so the deck shows the same pixels the
practical clusters. Trimming `L16`'s Section 1 to a recap frame is parked in `DEFERRED_TODO.md`.

**Alternatives rejected.**
- *Number it `32b` and leave the practicals at `33`.* Instructor's call: take `33` and renumber.
  Cheap here because both chapter folders were still untracked in git.
- *Its own chapter folder `09b_color_spaces/`.* Rejected: a 22-frame interlude does not justify a
  new `_quarto.yml` entry and chapter page, and the deck exists to serve the practicals that sit
  in the same folder. Promoting it later is a one-folder move.
- *Cut YCbCr and Lab to hit the 15-20 frame interlude target.* Instructor kept all four extra
  topics and accepted 22 frames.
- *The usual "equal RGB steps look perceptually unequal" framing for Lab.* Rejected on
  measurement: a single equal step near black vs near white only moves ΔE from 10.6 to 13.4,
  because Lab's cube-root `L*` partly cancels sRGB's gamma. The deck instead quotes the measured
  spread across the whole cube - ΔE 4.4 to 16.0 at a fixed RGB distance of 20, a 3.7× range
  against a just-noticeable threshold of ~2.3.

**What would change this.** If the CNN chapter is ever taught before clustering, this deck should
move with it rather than being duplicated. If the interlude grows past ~30 frames or gets its own
practical, promote it to a real chapter.

---

## #23 - The clustering deck gets a running example, and citations for every named method

**Date:** 2026-08-20 · **Status:** active

**Decision.** Six of eleven items from a pedagogical review of `32_clustering.tex` were applied
(instructor picked the six). The two structural ones:

1. **A running example.** A toy supermarket loyalty-card dataset (`customers()` in
   `py_src/cluster_demos.py` - age, monthly spend in drams, visits, online share) now appears
   **twice**: as the scaling-trap predict-first early in the k-means section, and as the
   centroid-profiling frame near the end. Deck went 66 -> 72 pages, 47 -> 52 frames.
2. **Originating citations** (author + year) on every named method, per `ml/SLIDE_STYLE.md`.
   All ten years web-verified on the day rather than recalled.
3. **A border-vs-noise frame** (added after an instructor question the same day). The deck defined
   core/border/noise but never showed *why* two adjacent non-core points get different verdicts.
   The frame zooms on the closest such pair: a border point needs a **core** point in its
   eps-ball, and sitting beside another border point earns nothing, because reachability
   propagates only through core points. Deck ends at 53 frames / 73 pages.

**Why.** The deck taught six algorithms well but never showed what a practitioner does with the
labels afterwards, and the hook promised "customer segments" that never arrived. Profiling
centroids and naming segments is the step students will actually be paid for. Separately, the
deck's most consequential practical warning (scale first) was a text box asserting a rule the
students never saw bite; now it is a measured demonstration - ARI against the true segments is
**0.42 raw vs 0.84 standardized**, with spend's standard deviation (63,790) against visits' (7.3)
explaining exactly why.

**Alternatives rejected.**
- *A real public dataset instead of synthetic customers.* Rejected: the scaling trap needs
  features whose units differ by four orders of magnitude AND a known ground truth to score
  against. Synthetic gives both; no tidy public dataset does.
- *Adding the segmentation content as a bullet on an existing frame.* Rejected - the point is
  that reading clusters is a distinct step, and burying it would repeat the original defect.
- *Leaving the scale-first box where it was.* It had to be **reworded to pose the question**
  rather than answer it, otherwise the new predict-first frame two lines later is spoiled. This is
  the same defect flagged (and left unfixed) on the DBSCAN predict-first frame - see below.

**Also fixed, found while verifying:** the Lloyd animation frame had been **silently clipping its
own footnote** ("converges, but only to a local optimum") on all six overlay pages since the deck
was written - the figure at `0.6\textwidth` was too tall, confirmed by bisecting variants of the
pristine original from git (title and wording changed nothing; width alone did it). Figure reduced
to `0.49`. Beamer reports **zero** overfull-vbox warnings, but
`non_essential/detect_clipped_slides.py` flags it by name in seconds - it had simply never been run
on this deck, which is why the bug outlived two reviews. See
`_learnings/2026-08-20-1745_the-clipped-slide-detector-works-nobody-ran-it.md`.

**What would change this.** If the practical (`33_*`) grows its own segment-profiling section, the
deck frame could shrink to a pointer. If the instructor prefers a real dataset for the scaling
trap, the synthetic customers can be swapped out - but keep a known ground truth, or the raw-vs-
standardized comparison becomes an assertion again.

**Not applied** (the other five review items, still open): the DBSCAN predict-first still prints
its answer above the question; the elbow figure shows an unrealistically clean elbow while the
prose calls elbows "often fuzzy"; the curse-of-dimensionality plot is still a fabricated TikZ
curve `3.2/sqrt(d)` dressed as measurement (also `REVIEW.md` #9); the hook's "how many groups?"
never pays off; and the two closing frames overlap.

---

## #22 - Clustering and dim reduction join the global numbering; syllabus.csv is deleted

**Date:** 2026-08-16 · **Status:** active

**Decision.** The last two classic-ML chapters stop using the legacy `chN`/`LNN` scheme and
continue the sequence the delivered chapters already use:

| was | now |
|---|---|
| `ml/ch4_clustering/` | `ml/09_clustering/` |
| `ml/ch4b_dimensionality_reduction/` | `ml/10_dimensionality_reduction/` |
| `clustering.qmd` | `09_clustering.qmd` |
| `dim_reduction.qmd` | `10_dimensionality_reduction.qmd` |
| `L13_clustering.{tex,pdf}` | `32_clustering.{tex,pdf}` |
| `solution_image_compression / land_cover / image_clusters.ipynb` | `33_*_solution.ipynb` |
| `L13b_dimensionality_reduction.{tex,pdf}` | `34_dimensionality_reduction.{tex,pdf}` |
| `L13c_umap.{tex,pdf}` | `35_umap.{tex,pdf}` |
| `solution_eigenfaces.ipynb` | `36_eigenfaces_solution.ipynb` |

Numbers 02-31 were already taken (28 = classic methods, 29-31 = time series and its practical),
so the sequence resumes at 32 with no collision.

**Why 33 is shared by three notebooks.** The three clustering practicals are one practical
session, not three lectures, and the number tracks the video slot. This follows the existing
`21_adult_lightgbm.ipynb` / `21_adult_lightgbm_solution.ipynb` / `21_trees_project.ipynb`
precedent in ch04. If they are ever recorded as separate sessions, they need 33/34/35 and
everything downstream shifts.

**`ml/syllabus.csv` deleted** at the instructor's instruction ("i dont care about it, we just use
the 00_plan"). It had drifted badly - it still carried `L13_clustering`, `L13b_pca_dim_reduction`
and a week ordering that no longer matched delivery. Two competing schedules is worse than one.
`ml/00_plan.md` is now the single registry, and its time-series numbers were corrected from
30/31/32 to the 29/30/31 actually on disk.

**Cross-references were swept, not just the filenames.** 32 files referenced the old paths.
Student-visible callbacks in `ch8_autoencoders/L22_autoencoders.tex` said "(ch4b)"; they now say
"the dimensionality-reduction chapter" rather than "ch10", because **`ml/ch10_diffusion/` still
exists** and a bare "ch10" would be ambiguous until the remaining `chNN_` folders get the same
treatment.

**Alternatives rejected.** *Give each clustering practical its own number* - over-commits to a
schedule that has not happened. *Renumber every remaining `chNN_` folder in the same pass* - far
beyond what was asked, and the deep-learning chapters are still being written. *Keep syllabus.csv
as a historical artifact* - it reads as current, which is exactly how it caused confusion.

**What would change this.** When the deep-learning chapters are delivered, they need the same
pass, and the `ch10_diffusion` / `10_dimensionality_reduction` ambiguity should be resolved then.

---

## #21 - Project 2 assigns a diagnosis, and the diagnosis was verified before it was set

**Date:** 2026-08-16 · **Status:** active

**Decision.** `10_dimensionality_reduction` gains a second, harder homework project: run the Project 1 eigenfaces pipeline
on **LFW** instead of Olivetti, watch it collapse, find out why, and fix it. Chosen by the
instructor over two alternatives (an intrinsic-dimension/embedding-distortion measurement project,
and a CLIP semantic-image-atlas project).

Before assigning it, the entire arc was **run** (`py_src/non_essential/validate_lfw_project.py`),
because the project asks students to discover a specific causal story and it would be indefensible
to assign that story unverified. It holds, and more cleanly than expected:

| | accuracy |
|---|---|
| Olivetti, PCA(150) + 1-NN (Project 1) | 0.920 |
| LFW, identical pipeline | 0.571 |
| majority-class baseline (Bush, 530/1288) | 0.411 |
| drop first 3 PCs | 0.655 |
| standardize pixels first | 0.575 |
| Fisherfaces (PCA -> LDA) | 0.820 |
| drop 3 + LDA | 0.820 |

**corr(PC1 score, image mean brightness) = +0.998**, and PC1 carries 20.4% of total variance.
PC2-PC5 correlate at |r| < 0.05. The fattest direction in a face dataset is literally *how bright
the photograph is*. That is the deck's "PCA is unsupervised, so the discriminative direction can
sit in a low-variance component" slide, demonstrated rather than asserted.

**Why this project over the other two.** It reuses Project 1 as its own control, so the collapse is
measured against the student's own prior number rather than an abstract baseline. It also has a
real intellectual payoff (supervised DR beats unsupervised DR when the nuisance variance dominates)
instead of ending at a picture.

**Two deliberate traps, both verified.** Standardizing pixels barely helps (0.575) because it
equalizes each *pixel* across the dataset and does nothing about a per-*image* brightness offset -
students who assume the two fixes are equivalent get contradicted by their own table. And
`drop 3 + LDA` exactly equals plain LDA, because once labels are in play LDA already assigns the
brightness axis no weight; task 10 asks students to explain that.

**Alternatives rejected.** *Intrinsic dimension + embedding distortion* - quantitatively the
richest, but it never fails at anything, and "measure a number" is a weaker arc than "your model
broke, find out why". *CLIP semantic atlas* - heavy overlap with the image-clustering practical
just built on the identical data (#17). *Extend Project 1 in place* - would leave the course with
one project where the lesson deserves a contrast between a lab dataset and a real one.

**What would change this.** If the ~200 MB LFW download proves a real barrier for students, swap to
a smaller in-the-wild face set and re-run the answer key. If an sklearn change moves the numbers
materially, update the key rather than the prose - the arc, not the digits, is the assignment.

---

## #20 - UMAP gets its own lecture (35_umap), ported from the instructor's LMU deck

**Date:** 2026-08-16 · **Status:** active

**Decision.** `10_dimensionality_reduction` becomes a two-lecture chapter. `34_dimensionality_reduction` keeps answering *what DR gives you and
when to use which method*; the new **`35_umap.tex`** (29 pages) answers *how UMAP actually
works*. It is a port of the instructor's own LMU student-assistant deck, copied to
`_reference_umap_lmu/` and rebuilt in course style.

**Why.** The course deck gave UMAP a single frame naming two hyperparameters, which is thin for the
algorithm students will use most. The LMU deck already covered the mechanism properly. The
instructor chose the full port over "figures only" and "grow to ~5 frames".

**Port decisions.**

- **Overlap compressed, not repeated.** Four LMU frames (motivation/curse, PCA recap, t-SNE recap,
  the three-way comparison table) are covered in more depth by 34_dimensionality_reduction, delivered immediately before.
  They collapse into one "Where we left off" bridge frame that keeps only the genuinely new claim:
  `KL(P||Q)` punishes tearing neighbours apart but not collapsing distant points together, so
  t-SNE's objective leaves global structure unprotected. That claim then pays off on the loss
  frame, where UMAP's cross-entropy is split into its attraction and repulsion halves.
- **The toy example runs at k=3, not k=2.** The LMU deck states `sigma_A ~ 0.4`. That is not what
  the binary search returns: at `k=2` the nearest neighbour alone contributes exactly
  `log2(2) = 1`, so the target is already met and `sigma -> 0` (verified: `sigma=0.01` gives a sum
  of 1.0035). At `k=3` the target 1.585 gives a genuine `sigma_A = 0.1532`.
- **The triangle apexes moved off-centre** (0.45/5.45, not 0.50/5.50). A centred apex puts two
  neighbours at exactly `rho`, pinning the sum at >= 2 against a target of 1.585 - also unsolvable.
  Found because the figure script *raises* on non-convergence instead of returning a fallback.
- **Hand-drawn hyperparameter grids became real runs.** The LMU deck sketched `n_neighbors` and
  `min_dist` effects as scattered TikZ dots; `py_src/umap_demos.py` now runs UMAP at those actual
  settings on Fashion-MNIST. Per `ml/SLIDE_STYLE.md`, and it is also just more honest. TikZ is kept
  only for the manifold sketch, the directed-edge pair and springs-and-magnets.
- **Every toy number on the slides is printed by the figure script** to `logs/umap_demos.log`, so
  the slides cannot drift from the math.

**Alternatives rejected.** *Figures only* - cheapest, but leaves the mechanism untaught. *Grow to
~5 frames* - the balanced option, rejected by the instructor in favour of depth. *Keep the LMU
recap frames for standalone use* - costs ten minutes re-teaching material from the previous slot.

**What would change this.** If the two lectures end up delivered weeks apart rather than back to
back, restore the compressed recap frames so 35_umap stands alone.

---

## #19 - 10_dimensionality_reduction's running dataset moves from 8x8 digits to Fashion-MNIST

**Date:** 2026-08-16 · **Status:** active

**Decision.** The dimensionality-reduction deck's running dataset changes from sklearn's 8x8
digits (64-D) to **Fashion-MNIST** (28x28, 784-D), cached as a committed 12,000-image stratified
subsample (`data/fashion_mnist.npz`, 5.3 MB, built by `py_src/fetch_fashion_mnist.py`). A single
extra frame uses the **CLIP embeddings already committed for 09_clustering** (#17) to show DR on a
real 512-D embedding space, drawn with the actual photographs.

**Why.** Instructor: "8x8 already looks quite terrible." It is not one bad figure - the digits were
the spine of the whole deck (hook, scree, reconstruction, denoising, t-SNE, UMAP, comparison). The
reconstruction frame was the worst case: at 8x8, `k=5` and `k=50` are both grey mush, so the
compression lesson was a claim rather than a demonstration. At 28x28 an ankle boot is unmistakable
at `k=50` and unrecognizable at `k=5`.

The numbers also teach better. Regenerated and verified:

- PC1 = **29.0%**, PC1+PC2 = **46.8%** (digits: 14.9% / 28.5%)
- 95% variance needs **184 of 784** components - a far stronger predict-first than "29 of 64",
  because students reliably guess "two or three"
- reconstruction at k = 5 / 20 / 50 keeps 61.7% / 78.6% / 86.3% of variance

**Also swept `REVIEW.md` (2026-07-07), which had never been applied.** All ten items addressed
except #10. Notably its item 1 - the deck stated "first PC ~12%, first two ~22%" while its own
scree figure showed 0.148 - was still live in the `.tex` thirteen months later. Item 10 (a 2x2
characteristic-polynomial worked example) is deliberately not done: the by-hand PCA frame already
carries real covariance and eigenvalue numbers, and a determinant derivation would push a
37-page deck longer for mechanics the linear-algebra course covers.

**Alternatives rejected.** *MNIST-784* - same resolution win, but retells the digits story and
wastes the second domain. *Olivetti faces* - the most dramatic reconstruction, but it is the
Project 1 dataset, and the review specifically praised deck and homework using different data.
*CLIP embeddings as the main dataset* - the most modern framing, but embeddings cannot carry the
compression/denoising half of the deck, since there is no image to rebuild. Hence: Fashion-MNIST
throughout, CLIP for exactly one frame.

**What would change this.** If the 5.3 MB committed npz becomes a problem, drop `PER_CLASS` in
`fetch_fashion_mnist.py` - PCA's explained-variance numbers are stable well below 12,000 samples,
but the slides quote them, so regenerate the figures and the `.tex` numbers together.

---

## #18 - ch20 is a deliberate retelling of one video, but its central experiment is re-run here

**Date:** 2026-08-14 · **Status:** active

**Decision.** `ml/ch20_subliminal_learning` (deck `L48`) follows Welch Labs' *These Numbers Can
Make AI Dangerous* beat for beat, at the instructor's request ("basically retell the video, don't
add too much"). The scope rule written into the chapter plan is: **if it is not in the video, it
needs a reason to be here.** Exactly three things were added, all of them corrections or
verifications rather than new material:

1. The MNIST experiment is **measured on this machine**, not quoted. `py_src/subliminal_mnist.py`
   writes `results/subliminal_mnist.json`; every figure derives from that file.
2. A **different-initialisation control**, which the video only implies. It is the falsifiable half
   of the argument and the thing that makes the GPT-4.1/GPT-4o anomaly land.
3. The token-entanglement source is corrected: it is a **blog post**, not an arXiv paper, and its
   mechanism (the softmax bottleneck) is named. The video says neither.

**Why re-run it.** Same reason as ch19: a measured number the instructor can defend beats a quoted
one, and it costs about a CPU-minute. It paid for itself immediately - the guard asserting the
auxiliary head receives zero gradient returned **exactly `0.000e+00`**, which is the single claim
the whole lecture rests on, and the theorem check returned **0/200 negative cosines with a shared
init against 91/200 without one**.

**The uncomfortable part, recorded rather than hidden.** The paper's headline (>50% MNIST accuracy)
and its most striking variant (distilling on *pure noise*) **did not reproduce at this scale**. We
get 10.0% -> 20.4% with a shared init against 11.6% -> 13.7% for the control, and only 14.4% on
noise. The paper does not publish the learning rate or schedule. The deck carries a frame saying
exactly this rather than quoting a number we did not obtain.

**Alternatives rejected.** *Quote the paper's 50% and show no run of our own* - cheapest, and it is
what the video does, but it gives up the one thing this repo can add. *Keep tuning until we hit
50%* - unbounded search against unpublished hyperparameters, on a laptop, for a number that is not
load-bearing; the qualitative effect and its dependence on shared initialisation are what the
lecture actually needs. *Drop the MNIST section* - it is the bridge between the language-model
result and the proof, and removing it would leave the algebra unmotivated.

**What would change this.** If the paper's code or hyperparameters become available and a short run
reproduces >50%, replace the measurements and delete the caveat frame. If a student review finds
the "what did not reproduce" frame reads as a failure rather than as method, reframe it - but do
not remove it.

---

## #17 - A third clustering practical uses CLIP as a black box, in ch4 rather than later

**Date:** 2026-08-14 · **Status:** active, but **relocated by #30** - the notebook and its
data now live in `ml/10_dimensionality_reduction/` as `37_image_clusters_solution.ipynb`.
The reasoning below still holds; only the chapter changed.

**Decision.** `09_clustering` gains `33_image_clusters_solution.ipynb`: 2000 Imagenette photos encoded
with **CLIP ViT-B/32**, clustered with k-means, displayed as a self-contained interactive HTML map
with thumbnail-on-hover. The encoder is **explicitly a black box** at this point in the course, with
a stated promise that chapters 6 and 9 explain it. Embeddings, thumbnails, labels and 40 text
vectors are precomputed into `data/imagenette_clip.npz` (3.2 MB) by
`py_src/embed_images_clip.py`; the student notebook needs numpy, sklearn and plotly only.

**Why.** It supplies the result the chapter otherwise lacks. Image compression has no labels, and
Sevan scored ARI 0.48 that collapsed to 0.16 once the lake was removed. Here the *same* k-means on
the *same* photos scores **0.048 on raw pixels and 0.939 on CLIP embeddings** - a twentyfold
difference from the representation alone. That measurement is the chapter's thesis, and nothing
else in it states the case as sharply.

CLIP specifically, over DINOv2 or a small CNN, because text shares the embedding space: each
cluster **names itself** by finding the nearest of 40 candidate English words, and it got 10 out
of 10 right with no labels involved. That turns the manual naming step from the Sevan practical
into an automatic one, and the runner-up words (church/clock, golf ball/parachute) are the
clearest available picture of what "distance" means in a learned space.

**Alternatives rejected.** *Wait for ch6 or ch9, where the encoder could be explained* - it would
strand the clustering chapter without this result for two months, and using a pretrained encoder
as a component is exactly how it is done in practice. *DINOv2* - slightly better pure-vision
features and a smaller download, but no text tower, so no self-naming. *No deep learning
(histograms, HOG)* - that is the baseline the notebook uses to demonstrate failure, not a
substitute for the payoff. *An unlabelled photo album* - loses ARI, and the chapter's evaluation
thread is what ties the three practicals together.

**What would change this.** If ch6 or ch9 later wants an image-embedding practical of its own,
this one should be checked for overlap rather than duplicated. If the CLIP download becomes a
problem for students, note that they never need it - only the instructor re-running the script does.

---

## #16 - The land-cover practical ships a committed 20 m npz, not a live data pull

**Date:** 2026-08-13 · **Status:** active

**Decision.** `ml/09_clustering/py_src/fetch_sevan_scene.py` is **instructor-side and run once**.
It queries Earth Search for a cloud-free Sentinel-2 L2A scene, crops a 1000x1000 window at
**20 m**, reprojects ESA WorldCover onto the same grid with nearest neighbour, and writes
`data/sevan_s2_crop.npz` (9.2 MB, committed). The student notebook opens that file with plain
`np.load` and needs **numpy, sklearn and matplotlib only**.

**Why.** The `ma` venv had **no geospatial stack at all** - `rasterio`, `rioxarray`,
`pystac-client` and `geopandas` were all missing, and installing them is a GDAL-shaped dependency
chain on every student machine an hour before class. A practical that can fail at `import
rasterio` has a failure mode unrelated to anything being taught. The npz also removes the network
from the critical path: the session works with the wifi down.

20 m rather than the native 10 m because at 10 m a 20 km square is 4M pixels and ~50 MB in git.
At 20 m the scene covers the same ground for 9.2 MB, k-means on the full cube runs in ~10 s on
the laptop, and **B11/B12 arrive at their native resolution** instead of being upsampled - and
those two bands are what separate bare soil from built-up from dry grass, so the trade buys
accuracy rather than costing it.

**Alternatives rejected.** *Students query the STAC API themselves* - teaches real data
acquisition and lets them pick their own region, but costs a geospatial install per machine,
class time on setup, and a hard network dependency; kept as a homework bonus instead, since the
fetch script is in the repo. *Copernicus Data Space* - needs an account; the AWS
`sentinel-2-l2a-cogs` bucket is free, unauthenticated and not requester-pays. *10 m with a
smaller footprint* - a 10 km square loses the steppe and most of the class variety.

**What would change this.** A repo-wide geospatial stack arriving for some other chapter, which
would make the live-fetch version nearly free. Or the crop needing to change often, which would
make a committed binary the wrong place to keep it.

---

## #15 - Clustering gets a second practical: land cover, not a second image task

**Date:** 2026-08-13 · **Status:** active

**Decision.** `09_clustering` gains a second practical, **unsupervised land-cover mapping of
Lake Sevan** (`33_land_cover_solution.ipynb`), alongside the existing k-means image-compression
project. Design in `33_land_cover_OUTLINE.md`. Not yet scheduled - `00_plan.md` still
shows Aug 21 as the image-compression slot, and which one takes it is an open call.

**Why.** Image compression exercises roughly a quarter of a 47-frame deck: k-means, mini-batch,
elbow, silhouette. The rest is unreachable *by construction*, not by omission - RGB pixels have no
labels, so the deck's entire external-evaluation section (ARI, AMI, the label-permutation
problem) cannot be practised, and quantization never asks what a cluster *is*, because the
clusters are colours about to be thrown away. Land cover reaches all of it: naming clusters from
mean spectra, GMM soft assignment with a physical meaning, DBSCAN failing for a stateable reason,
and ARI/AMI against ESA WorldCover.

**Alternatives rejected.** *Gaia star clusters with HDBSCAN* - the strongest fit for the deck
(95 % of points are correctly noise, which k-means cannot express) and a genuinely current
published method, but the instructor chose the locally-grounded option. *NBA hidden positions* -
best story, weakest visual payoff. *A tabular customer-segmentation exercise* - covers the same
concepts with none of the visual result. *Extending the image practical instead* - would not have
produced labels, which is the whole point.

**What would change this.** If the schedule can only fit one clustering practical, this one
covers strictly more of the deck than image compression and should take the slot; the choice is
then which to demote to homework-only.

---

## #14 - Superposition and SAEs stay in ch8; ch19 gets them as a callback only

**Date:** 2026-08-13 · **Status:** active

**Decision.** The new mechanistic-interpretability chapter (`ml/ch19_mech_interp`) **does not
re-teach** superposition, polysemanticity, dictionary learning, L0, feature splitting, dead
features, or the SAE objective. All of it stays where it already is - `ml/ch8_autoencoders/L22`,
section *"Sparse autoencoders and interpretability"*, plus the `HW1_sae_rnn.ipynb` lab where the
students implement one. ch19's L47 opens by naming the callback (*"you built one of these"*) and
spends its frames only on what is new: **using** a pretrained SAE at LLM scale, transcoders,
attribution graphs, and steering. Working rule written into the chapter plan: **if an L47 frame
duplicates an L22 frame, cut the L47 one.**

**Why.** The overlap was discovered while outlining, not after building. `L22` already covers
superposition, the decoder-columns dictionary picture, L0, ablation-as-evidence, Golden Gate
Claude, the *"SAEs Do Not Find Canonical Units of Analysis"* caveat, **and** a closing frame that
forward-points to attribution graphs. A chapter arriving ~2 months later and re-deriving that
material would spend roughly a third of a session telling students something they already
implemented in homework. Framing L47 as the delivery of a promise L22 already made is both
cheaper and a better story.

**Alternatives rejected.** *Move the SAE material out of ch8 and into ch19* - it belongs in the
autoencoder chapter pedagogically (an SAE **is** an autoencoder, and that is the cleanest moment
to teach it), and ch8 is already delivered, so moving it would strand the existing homework.
*Re-teach it briefly in ch19 for students who missed ch8* - this is what produces the duplicate
half-explanations the acronym rule already fights; signpost instead.

**What would change this.** ch8 being cut or restructured, or the SAE section moving out of L22.
Either would leave ch19's L47 standing on a callback to nothing, and section 1 would have to grow
from three recap frames into a real treatment.

---

## #13 - ch19 deck numbers are L45-L47, build order, not delivery order

**Date:** 2026-08-13 · **Status:** superseded by #37 (2026-09-22)

**Decision.** The mech-interp decks are numbered **L45, L46, L47** - continuing from L44 (agents)
- even though the chapter is scheduled for delivery in mid-October, directly after **L26**
(transformers). The L-number is a **build-order identifier**. It does not encode when a deck is
taught.

**Why.** The correspondence between L-number and delivery order was already broken before this
chapter existed: L37 (tabular FM) and L38 (VLA) are swapped relative to the schedule, and the
whole L41-L44 range (RAG, agents) does not appear in `ml/00_plan.md`'s schedule table at all.
Numbering this chapter by delivery order would fix the ordering for one chapter while making the
global inconsistency harder to reason about, because two conflicting conventions would then be in
use simultaneously.

**Alternatives rejected.** *`L26b/c/d`* - preserves delivery order locally, but wedges three decks
into a gap and implies they are sub-parts of the transformer chapter, which they are not.
*Renumber the whole DL half by delivery order* - correct in principle, but it would rewrite
filenames, `_quarto.yml` paths, and YouTube playlist numbers across ~20 delivered decks, and the
YouTube numbers are already published.

**What would change this.** A general renumbering of the deep-learning half, which
`DEFERRED_TODO.md` already carries as a housekeeping item. If that happens, this chapter is
renumbered with everything else, not before.

---

## #12 - L13's agglomerative animation uses Ward, not centroid linkage

**Date:** 2026-08-09 · **Status:** active

**Decision.** `fig_agglo_anim` in `ml/09_clustering/py_src/cluster_demos.py` builds its
dendrogram with **Ward** linkage. The frame's story changes from "merge the two clusters whose
midpoints are closest" to "merge the two clusters that cost the least extra spread."

**Why.** Centroid linkage is the one linkage that can produce non-monotonic merges, and on these
seven toy points it did. The merge distances ran `0.58 0.64 0.65 0.67 2.62 2.50` - the **root
merge (2.50) sat below its own child (2.62)**, so the red root bar was drawn *underneath* the
black bar it was supposed to span. That directly contradicts the next frame, which teaches
"the largest vertical gap is a natural place to cut," a rule that only holds if merge height
never falls. Ward gives `0.58 0.64 0.67 0.75 3.70 4.63` - strictly increasing. It also matches
the deck's own claim two frames later that Ward is "the common default," and `fig_dendrogram`
already used Ward, so the two dendrograms in the deck were previously built with different
linkages.

**Cost accepted.** The "distance between the midpoints you can see on the left" reading is gone;
Ward's merge cost is not a distance between the two `x` markers. The markers still show where
each cluster sits and the dashed line still shows which two merge, so the visual survives, but
the number in the title is no longer something the student can measure off the scatter.

**Alternatives rejected.** *Nudging the seven toy points* so centroid linkage happens to stay
monotonic - keeps the midpoint story, but leaves an inversion-capable linkage in a figure that
teaches monotonicity, so it fixes the symptom on this data only. *Leaving it and adding a
warning* - turns a bug into a caveat, but the next frame still teaches a rule the picture breaks.

**Guard added.** The generator now asserts `np.all(np.diff(Z[:, 2]) >= 0)` and raises if the
linkage ever inverts again, so this cannot come back silently.

**What would change this.** Wanting the midpoint-distance reading back badly enough to redesign
the toy points around single linkage (also monotonic) instead.

---

## #11 - ch16 borrows 33 full-bleed video stills, at a density that is deliberately high

**Date:** 2026-08-08 · **Status:** active

**Decision.** Stills pulled from the Welch Labs LeCun documentary go into L39/L40 as
**full-bleed frames with no caption**, attributed with a small corner node, at roughly **one page
in three**. They are never redrawn into house style.

**Why.** The instructor's framing settled it: *"I'm fine with guided screening, the important
thing is student content, not author."* I had argued the opposite - that a deck cutting to
someone else's artwork every third slide stops feeling like ours - and that objection was
correctly overruled. Optimising for the deck feeling ours is a worse objective than the room
understanding JEPA, and the borrowed architecture diagrams are better than what I would draw.

**The line that was held.** Borrowed stills carry **architecture and narrative**; Python carries
**every number and every measurement**. A still is someone else's explanation; the I-JEPA
ablation bars are our evidence. Three planned figures were cut because a still did the job
better; the three-panel architecture figure was *kept despite* having a still, because the deck
points back to it five times and it must be in our visual language.

**Alternatives rejected.** Redrawing everything in house style (weeks of figure work, worse
diagrams); ~16 stills, architecture only (my recommendation - overruled); captions under each
still (breaks full-bleed, and the surrounding frames already carry the argument).

**What would change this.** A rendered-slide review reporting that the deck reads as a screening
rather than a lecture, or a licensing situation that makes 33 borrowed frames untenable.

---

## #10 - ch16 (JEPA) ships as two decks, explanatory only, and refuses to pick a side

**Date:** 2026-08-08 · **Status:** active

**Decision.** New chapter `ml/ch16_jepa/`, decks **L39** (the objective) and **L40** (world
models), registered after `ch15_vla`. **No model is trained; every plotted number is transcribed
from a paper.** No student project. The chapter is written to leave the LeCun-versus-LLMs
question **open**.

**Why.** The chapter's subject is the *objective*, not an architecture - the question the course
had been answering implicitly for fifteen chapters without asking: what should a model be asked
to predict? The evidence is unusually clean, from I-JEPA Table 7: same architecture, same
masking, **66.9** predicting representations vs **40.7** predicting pixels, with the pixel run
getting **60% more** training.

Two decks because there is a real conceptual boundary: L39 has no time axis at all (I-JEPA works
on one still image), and time plus actions is what turns the objective into a world model.

**Explanatory only** follows the ch14 precedent. One exception was proposed - a toy collapse
demo, seconds of CPU, showing embedding variance going to zero while the loss looks excellent -
and the instructor deferred it. L39 frame 15 now argues it in words instead, and the plan is
written so the figure can drop in as frame 15b without renumbering anything.

**Refusing to pick a side is load-bearing, not politeness.** The chapter's own scoreboard is two
green, two red: good efficient encoders (supported), planning with a video world model
(supported, slowly), intuitive physics (**not** supported - IntPhys 2), replacing next-token
prediction (**not** demonstrated). Both student reviewers independently reached that verdict
before the deck stated it.

**One figure refuses to draw a number.** `physics_gap.pdf` plots the human range as a **shaded
85-95% band** rather than three bars, because Meta reports it as a band with no per-benchmark
figures, and model performance only qualitatively as "at or near chance". Inventing three human
bars would have made the one chart intended to keep the chapter honest the only one built on
fabricated numbers. The limitation is printed on the figure itself.

**Alternatives rejected.** One combined deck (drops either the ablations or the planning loop -
and after the L40 restructure it would orphan the hierarchy section that answers the chapter's
sharpest criticism); running the collapse experiment (deferred, in `DEFERRED_TODO.md`); the
LeWorldModel term project (deferred - it is the only reproducible model in the chapter, single
GPU and a few hours, so it will be worth revisiting); deriving energy-based models properly
(that is its own lecture - stated with one picture instead, per the ch11/ch12/ch14 precedent).

**What would change this.** V-JEPA-style physical reasoning clearing the IntPhys 2 gap would make
the "not supported" row wrong and require rewriting L40's close. A JEPA-based language model
competitive with frontier LLMs would do the same to the fourth row. Either would be a reason to
revisit, not a reason to soften the current text.

---

## #9 - ch12 (vision-language models) ships as two decks with figures only, no trained model

**Date:** 2026-08-07 · **Status:** active

**Decision.** New chapter `ml/ch12_vlm/`, decks **L33** (how a model sees) and **L34** (how a
model draws), registered between `ch11_rl` and `llm_training`. **Intuition-first**, not full
derivations. **No neural network is trained anywhere in the chapter.**

**Why.** The course could explain transformers (ch9), autoencoders (ch8) and diffusion (ch10)
but not how a chat model reads a pasted photo - the single most visible AI capability to a
non-specialist, and the natural convergence point of four earlier chapters. Two decks because
"seeing" is a settled engineering recipe while "drawing" is an open architectural argument;
that is a real conceptual boundary, not an arbitrary split at 47 frames.

Intuition-first is a **deliberate deviation from `ml/SLIDE_STYLE.md`** (which asks for full
step-by-step derivations), matching the precedent set by `ch11_rl`. It shows in exactly two
places: the contrastive loss and the VQ straight-through estimator, both described in words.

**The chapter still measures something.** `fig/vq_quantization.pdf` fits a k-means codebook on
ch10's 4,481 letters, which is clustering rather than network training (~8 s):

| Codebook K | 8 | 32 | 128 | 512 |
|---|---|---|---|---|
| Reconstruction MSE | 0.01819 | 0.01064 | 0.00844 | **0.00654** |

Two results are taught from it: sharply diminishing returns (128 -> 512 buys 22% for 4x the
vocabulary), and visible stroke breakup even at K=512 because each patch is quantized with no
knowledge of its neighbours. The second is **#8's finding again** - 1-2 px strokes are what
every compression scheme destroys first.

**Alternatives rejected.**
- *Train a VQ-VAE plus an autoregressive generator on the ch10 letters and race it against the
  diffusion model* - the strongest idea in the plan, and cut by the instructor as too much
  build. The chapter now cites published comparisons instead of running its own.
- *A real CLIP zero-shot run on the Armenian letters* - cut. It needs a ~350 MB download and a
  new dependency (`open_clip` or `transformers`), which is a dependency choice that was not on
  the table. Parked in `DEFERRED_TODO.md`.
- *One long deck* (the ch11 shape) and *three decks* - rejected for the boundary reason above.

**What would change this.** If the chapter gets a homework slot, the cut AR-vs-diffusion
project is the obvious candidate and would give the chapter a project matching ch10's and
ch11's. If GPT-4o's architecture is ever published, the L34 "known vs inferred" frame needs
rewriting - it is currently the one frame in the chapter that could teach something false.

---

## #8 - The ՊԱՆԻՐ denoiser is a ONE-level UNet at ch=96; #7's two-level design was the bug

**Date:** 2026-08-07 · **Status:** active · **supersedes #7**

**Decision.** `LEVELS = 1` (24 -> 12 -> 24, a single halving) at `ch=96`, **1.50M params**,
10000 steps. Trained on a rented T4 via the Colab CLI, not locally.

**Why.** #7 assumed capacity was the constraint and went from 266k to 7.03M params. It was
wrong, and the measurement is unambiguous:

| arch | params | steps | final loss | samples |
|---|---|---|---|---|
| 2 levels, 24x24 | 7.03M | 20000 | 0.038 | fragments |
| 2 levels, 32x32 | 7.03M | 10000 | **0.9994** | diverged |
| **1 level, 24x24** | **1.50M** | **10000** | **0.0269** | **legible letters** |

A **4.7x smaller** model produced the best loss of any run and the first readable ՊԱՆԻՐ.
The cause is the same property that made crop-to-ink mandatory in #6: **the strokes are 1-2 px
wide.** Halving twice (24 -> 12 -> 6) leaves them sub-pixel in the deep layers, so the extra
capacity models a representation from which the letter has already been erased. Halving once
keeps them. The 20000-step run also plateaued by ~step 4000, ruling out training length.

**Alternatives rejected.**
- *More capacity* (#7's answer). Falsified above.
- *More steps.* The progression figure shows no change from step 4000 to 20000.
- *32x32.* Not rejected - **untested**. That run diverged (loss 0.9994 = predicting zero)
  because `lr=2e-3` is too hot for 7.03M params; the same run at 24x24 had already shown a
  27.32 loss spike over its first 250 steps. Retest with a lower LR before concluding anything.

**Cost accepted.** The UNet is now built from `ModuleList`s with `levels` as a parameter, so
**state-dict keys changed** and every checkpoint predating this entry is unloadable. Given all of
them produced unusable samples, nothing of value was lost.

**What would change this.** If a 32x32 run at a lower LR beats this, revisit - more pixels is the
other way to stop downsampling from destroying strokes. `pack_mashtots.py` takes a size argument
and `TAG` keeps experiment artifacts apart, so that test is ~10 min on a T4.

---

## #7 - The ՊԱՆԻՐ denoiser is a two-level UNet at ch=64, not digits_ddpm's TinyUNet

**Date:** 2026-08-06 · **Status:** active, **outcome pending** (6000-step run in flight)

**Decision.** `train_panir_ddpm.py` uses its own **two-level** conditional UNet
(24 -> 12 -> 6 -> 12 -> 24, skips at both scales, conditioning injected at all three),
**ch=64, 3.13M params**, rather than reusing `digits_ddpm.py`'s TinyUNet.

**Why.** The first full run *did* converge - loss 1.2 -> 0.0344 - but the samples were
malformed and **Ի effectively failed to render** (per-class ink 0.059 against 0.099-0.123 for
the others; 0.024 in the generated word). Loss went flat at **step ~800** and the remaining
5,200 steps bought 0.005. Flat loss plus bad samples is a capacity limit, not undertraining,
and TinyUNet is 266k params with a single down/up level - built for 8x8 digits, not 24x24
cursive across 5 classes. Notably the *thinnest* input class (ink 0.131 vs 0.16-0.21) became
the failed output class.

**Why ch=64 specifically.** Measured at 4 threads: **ch=48 -> 1274 ms/step, ch=64 -> 1288,
ch=96 -> 3245.** ch=64 buys 1.8x the parameters of ch=48 for ~1% more time - the step is
memory-bound at this size, so the capacity is nearly free - while ch=96 costs 2.5x.

**Alternatives rejected.**
- *More steps on TinyUNet.* The loss curve was flat for 5,200 steps. Nothing there to gain.
- *Drop to 16x16*, which is what #6 prescribed for trouble. Rejected because resolution was not
  what bound the first run; the same architecture would simply fail faster.
- *ch=96.* 5.4 h per run for capacity this dataset almost certainly does not need.

**Cost accepted.** The step-timing probe (a tight loop over one cached batch) predicted 1288 ms;
the real loop runs at **3.86 s/step**, so a 6000-step run is ~6.4 h rather than ~2 h. The probe
did not model per-step data indexing or memory pressure and should not be trusted for future
estimates without a real-loop check. The run was left at BelowNormal priority regardless, per the
freeze-safety rule in `diffusion_lib.py:23`.

**What would change this.** If the letters are still malformed after this run, capacity is *not*
the binding constraint and the next suspects are the data volume (~900 images/class) and the
per-glyph size normalization from #6 - not a still-larger model.

---

## #6 - The diffusion homework trains on five Armenian letters at 24x24, vendored as one .npz

**Date:** 2026-08-05 · **Status:** active

**Decision.** `ml/ch10_diffusion` gets a homework after all (reversing the "lectures only" call in
`DIFFUSION_CHAPTER_PLAN.md`), built on **five** classes of the Kaggle *Mashtots Dataset v2* -
**Պ Ա Ն Ի Ր**, which spell **ՊԱՆԻՐ** - preprocessed to **24x24** and committed as a single
**1.25 MB `.npz`** (`data/mashtots_panir_24.npz`). Students never touch Kaggle.

**Why.**
- *Five letters, not 78.* The word is the payoff: generate each letter class-conditionally, paste
  them side by side, and the result is visibly wrong because every letter comes from a different
  hand. That failure *is* the lesson about global coherence. ՊԱՆԻՐ also happens to be this course's
  difficulty unit. Five classes give ~4,481 images, against `digits_ddpm.py`'s 1,797.
- *24x24.* Measured, throttled to 4 threads on a loaded machine: **16x16 = 22.5 min/run,
  24x24 = 35.2 min, 32x32 = 109.1 min** for 6,000 steps. 32x32 is 3.1x the time of 24x24 for 1.8x
  the pixels - superlinear, so it is disqualified. 16 -> 24 costs only 1.56x and the glyphs are
  visibly better (`mashtots_letters.html` shows both).
- *Crop to the ink box before resizing.* Not an optimization - required. The glyph fills only
  ~34-40 px of the 64 px frame, so a naive resize applies a 4x reduction to 1-2 px strokes:
  ink fraction **0.133 vs 0.258** at 16x16, peak brightness 134 vs 154. A font-rendered probe missed
  this entirely because font strokes are 5-8x thicker than this handwriting.
- *Vendored `.npz`.* The source is a **competition**, so raw access needs an account, an API token
  and accepting the rules. Every other dataset in this course is a one-liner.

**Alternatives rejected.**
- *All 78 classes.* ~900 images/class either way, but 78-way conditioning on a CPU budget buys
  nothing the word demo needs.
- *64x64 native.* Hours per run. The chapter's own `digits_ddpm.py` docstring already made this call
  for MNIST, though note its "hours" figure is for 60,000 images, not our 4,481.
- *Pretrained Stable Diffusion via `diffusers`.* Teaches none of L27-L30 and is minutes per image on
  an Iris Xe. `diffusers` is not even installed.
- *Font-rendered letters (Sylfaen + augmentation).* Zero download and fully reproducible, but real
  handwriting is the better story and makes the per-writer inconsistency genuine. Kept as a fallback.

**Cost accepted.** Per-glyph cropping normalizes every letter to the same size, discarding the
natural ~3x size spread (19-57 px), so the model cannot generate size variation. Stroke weight and
slant survive, which is enough for the inconsistency lesson.

**What would change this.** If a training run at 24x24 fails to converge in ~35 minutes, drop to
16x16 rather than adding steps. If the letters Ի and Ր turn out to be confusable at 24x24 (they are
near-twins in cursive), swap one and re-pack - `extract_mashtots.py` and `pack_mashtots.py` are
parameterized by a single `LETTERS` list and the raw zip is kept.

---

## #5 - GANs get two decks in the generative thread, not a chapter after diffusion

**Date:** 2026-08-03 · **Status:** active

**Decision.** New chapter `ml/ch8b_gans/` with **L23b** (the adversarial game) and **L23c**
(applications and evaluation), delivered between L23 (VAE) and L24 (attention). The generative
thread now runs **L22 -> L23 -> L23b/L23c -> L27-L31**.

**Why.** GANs were referenced by three delivered decks and taught by none: L19 shows StyleGAN faces,
L23's comparison table calls GANs "unstable", and L28 had to teach mode collapse from scratch so its
"diffusion is just an MSE" argument would land. Verified by grep: "generative adversarial" appeared
in **zero** built decks. Placing the material *before* diffusion converts L28's improvised teaching
into a genuine callback, which has now been done.

**Alternatives rejected.**
- *L32, a chapter after diffusion.* Cleanest numbering, no suffixes. Rejected because the diffusion
  chapter spends five lectures comparing against a model students would not yet have met.
- *Fold into `ch8_autoencoders` as L23b.* Least churn, and the VAE-vs-GAN table already lives there.
  Rejected because the folder name would stop describing its contents.

**Cost accepted.** A `b`/`c` suffix in the lecture numbering, following the existing `L13b`
precedent. Renumbering L24 onward was never considered - it would break every cross-reference in
four chapters.

**What would change this.** If the generative material is ever reorganized into one large chapter,
these two decks and `ch10_diffusion` should merge rather than stay adjacent.

---

## #4 - L30 builds cross-attention itself; the merge-to-4-decks fallback is withdrawn

**Date:** 2026-08-03 · **Status:** active

**Decision.** (a) The diffusion chapter does **not** depend on `ch9_attention`'s unwritten decks:
L30 builds cross-attention in one frame from the Q/K/V material L24 already teaches. (b) The
"merge L27 into L28 to get back to four decks" fallback recorded in #3 is withdrawn.

**Why.** An adversarial review of the chapter plan checked both claims against the repo and both
failed. `L24_attention.tex` contains zero occurrences of "cross-atten", and **L25 and L26 do not
exist** - `ml/ch9_attention/` holds one deck of a planned three. So the original "the only place the
transformer chapter is load-bearing" note pointed at material nobody has written. Building the
concept locally costs one frame and removes the ordering constraint between two chapters entirely.

On (b): the fallback claimed a merged deck would run "~32 frames". The actual arithmetic is
17 + 20 = 37 numbered frames, and once the mandatory `[plain]` section-transition and Outline frames
are counted (`SLIDE_STYLE.md:63`) it is ~56 pages - larger than any deck in the course
(measured: L24 = 53, L17 = 47, L22 = 43). It was not a compression, it was two lectures relabelled.

**Alternatives rejected.**
- *Ship L26 first, then L30.* Correct dependency order, but it blocks a chapter the instructor asked
  for on a backlog item with no date.
- *Keep the merge option "just in case".* Rejected because the number in it was wrong; an escape
  hatch nobody has checked is worse than none.

**What would change this.** If L26 ships before L30 is built, the cross-attention frame becomes a
recap instead of new teaching. If the calendar forces a cut, cut scope (end the chapter at latent
diffusion, drop flow matching and video) rather than merging decks.

---

## #3 - Diffusion chapter scope: full derivation, through latent diffusion and video

**Date:** 2026-08-03 · **Status:** active

**Decision.** `ml/ch10_diffusion/` covers diffusion from the forward process through to video
models, deriving the DDPM loss in full rather than asserting it. Planned as **five decks
(L27-L31)**, not four.

**Why.** The instructor chose "full derivation" and "add latent diffusion + video" when asked. The
five-deck count follows from that pair: the ELBO -> L2 -> epsilon-prediction chain is a deck on its
own, and latent diffusion + flow matching + video is another. Four decks would have meant either
compressing the derivation (contradicting the first choice) or dropping the video material
(contradicting the second). The instructor's stated fallback was "build the full one, and maybe
later make it smaller," so the plan is built at full size with the merge points marked.

**Alternatives rejected.**
- *Intuition-only (no ELBO).* Fastest and most visual, but the loss function arrives unexplained -
  and students have already met the ELBO in L23 (VAE), so the machinery is not new to them.
- *DDPM only, stop at MNIST.* Would leave out conditioning and guidance, i.e. the part that makes
  text-to-image actually work, and would not pay off the L23 "diffusion is today's SOTA" claim.
- *Four decks.* Rejected as dishonest packaging of the chosen scope rather than a real reduction.

**What would change this.** If L27-L31 overruns the calendar, merge L27 (forward process) into L28
(the loss) - the merge point is marked in `ml/ch10_diffusion/DIFFUSION_CHAPTER_PLAN.md`. If students
stall on the ELBO derivation in delivery, demote it to an appendix deck and teach the vector-field
route as the main line.

---

## #2 - Two reference videos, deliberately chosen to be complementary

**Date:** 2026-08-03 · **Status:** active

**Decision.** The chapter is sourced from **two** videos, not one: Welch Labs / 3Blue1Brown
"But how do AI images and videos actually work?" (37:20) for intuition, and Deepia
"Diffusion Models: DDPM" (32:05) for the derivation. Both fetched at 1080p into
`ml/ch10_diffusion/_reference_*/`.

**Why.** Neither covers the chapter alone, and the gap is structural rather than a matter of taste:
Welch Labs never writes down the ELBO, and Deepia never covers conditioning or guidance (he defers
score-based/SDE to a later video). Welch Labs supplies *why* DDPM adds noise during sampling - shown
geometrically on a 2D spiral - which Deepia only gets to algebraically. Deepia's closing frame puts
FFHQ diffusion samples beside VAE samples, which closes the L23 VAE "blurry" cliffhanger with
evidence rather than assertion.

**Alternatives rejected.**
- *Welch Labs alone.* Was the original single-video request; leaves the loss unexplained, which is
  incompatible with decision #3.
- *Lilian Weng's blog / the DDPM paper directly.* Both are better references but neither yields
  slide-ready visuals, and the chapter's figure budget is the binding constraint.

**What would change this.** Deepia's promised score-based/SDE follow-up, if it lands, would be a
better source for the DDIM material than the Welch Labs treatment currently planned for L29.

---

## #1 - Diffusion gets its own chapter; `ch9_genai` narrowed to `ch9_attention`

**Date:** 2026-08-03 · **Status:** active

**Decision.** Created `ml/ch10_diffusion/` as a standalone chapter and renamed
`ml/ch9_genai/` -> `ml/ch9_attention/`. `ch9` keeps attention, transformers, and the LLM-training /
RLHF track; generative models move to `ch10`.

**Why.** Four planning documents (`ch6_cnn/L17`, `ch6_cnn/L19`, `ch6_cnn/CNN_CHAPTER_PLAN.md`,
`ch5_neural_networks/CNN_BLOCK_DESIGN.md`) handed diffusion off to "the GenAI chapter," and the ch9
plan itself said "later GenAI parts (generative models) extend the same chapter." That would have
made ch9 carry attention + transformers + LLM training + diffusion + GANs in one folder. Diffusion's
prerequisite spine is the VAE (L23) and CLIP, not the transformer stack, so it does not depend on
most of ch9. Renaming ch9 at the same time stops the folder name from implying it owns all of GenAI,
which is what caused the ambiguity in the first place.

**Alternatives rejected.**
- *Diffusion inside `ch9_genai`.* What the existing plans literally said. Rejected because the
  folder was already the largest in the course and the two topics share few prerequisites.
- *New `ch10` but leave `ch9_genai` named as-is.* Least churn, but preserves the misleading name -
  the next person adding GAN or RLHF material faces the same ambiguity again.

**Cost accepted.** The rename touched 76 tracked files (`git mv`, history preserved) plus five
files carrying the literal string. Decision #1 in `ml/ch9_attention/ATTENTION_CHAPTER_PLAN.md` is
marked superseded rather than rewritten. `_quarto.yml` did not reference ch9, so the site build is
unaffected.

**What would change this.** If the LLM-training track grows large enough to want its own chapter,
`ch9_attention` should split again rather than absorb it.
