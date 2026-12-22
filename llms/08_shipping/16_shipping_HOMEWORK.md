# Homework, video 16: your agent behind an address

No bank card, no Docker and no key are needed for tasks 1-6. The template is in `app/`; its README says how to start it.
Send nothing private to a free model: its owner may use the text.

1. **Break it on purpose.** Start the app with the fake model. Get each of these answers from it: 200, 422, 429, and 503 `budget`
   (set `DAILY_BUDGET` so that three questions fit). For each, copy the line from `logs/requests.jsonl`. Which one has no line, and why?

2. **By hand, before you publish anything.** Your project's agent makes 3 model calls per question, together 2,500 tokens in and 300
   out, at \$0.10 and \$0.50 per million. What does one question cost? A class of 30 asks 5 questions each: what does the lesson cost?
   Which `DAILY_BUDGET` and `MAX_COST_PER_CALL` do you set?

3. **One word.** Change `def ask` to `async def ask` in `main.py`. Predict the last visitor's wait for 10 visitors, then measure:

   ```python
   # crowd.py    uv run python crowd.py
   import asyncio, time
   import httpx

   async def visitor(client, start):
       reply = await client.post("http://127.0.0.1:8000/ask", json={"text": "Is it raining?"})
       return reply.status_code, round(time.perf_counter() - start, 1)

   async def main():
       async with httpx.AsyncClient(timeout=120) as client:
           start = time.perf_counter()
           print(await asyncio.gather(*[visitor(client, start) for _ in range(10)]))

   asyncio.run(main())
   ```

   Then change it back and measure again.

4. **An access code.** A stranger who finds the address should not get in. Add a setting `ACCESS_CODE`; a question without the right code
   gets 401 and costs nothing. Write the two tests first (wrong code: 401 and the model was not called; right code: 200).

5. **Your own agent.** Replace the prompt and the tools with those of your project. Every model call goes through `ask_model`. Add one test: your
   tool fails, and the visitor still gets an answer.

6. **Docker on paper.** Put these lines in the right order, and say which of them run again after you change (a) one line of
   `main.py`, (b) `uv.lock`:

   ```text
   CMD ["python", "-m", "agent_app"]
   COPY agent_app ./agent_app
   FROM python:3.14-slim-trixie
   RUN uv sync --locked --no-dev
   WORKDIR /app
   COPY pyproject.toml uv.lock ./
   COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
   ```

**If you want more**

7. **A real model without a card.** Either Google AI Studio's free key (the third door of video 15's homework), or an OpenRouter account and
   a model whose name ends in `:free` (20 questions a minute, 50 a day). Set `PRICE_IN=0` and `PRICE_OUT=0` for a door that sends no cost.
   Ask 10 questions and run `uv run python -m agent_app.report`. What was slow, the model or the tools?
8. **Build the image in the browser.** Open your repository in GitHub Codespaces (free hours, no payment details). `docker build`, then
   change one comma and build again. Write down both times and the size.
9. **A real address.** Deploy on a free host that asks for no card, and let a classmate open it on another network. Send the address and
   the log line of the classmate's question. Delete the app when the course is over.

<details><summary>Short answers</summary>

- **1.** 422 has no line: the question never reached `ask`, FastAPI refused it before.
- **2.** (2,500 x 0.10 + 300 x 0.50) / 1,000,000 = \$0.0004 a question, 150 questions = \$0.06. A budget of about \$0.20 leaves room. One call: about
  833 in and at most 1,500 out (`MAX_ANSWER_TOKENS`): (833 x 0.10 + 1,500 x 0.50) / 1,000,000 = \$0.00083, rounded up to 0.001 or 0.002.
- **3.** The fake model waits 1 s: about 10 s with `async def`, about 1 s with `def`. With 10 questions from one address you are exactly at the
  limit of 10 a minute: wait a minute before the second run, or raise it.
- **6.** FROM, COPY uv, WORKDIR, COPY list, RUN, COPY code, CMD. (a) `COPY agent_app` and what follows; (b) from `COPY pyproject.toml uv.lock` on.

</details>
