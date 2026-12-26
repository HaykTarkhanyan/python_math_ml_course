# A live speech-to-speech model talks well and cannot be trusted with the plan

Gemini Live 1 through OpenRouter, six real test interviews with a synthetic candidate (`llms/interview_prep/app`, DECISIONS #147).

**Symptom.** With the plan in the prompt and in two tools (`next_question`, `end_interview`), the interview sounded fine and was wrong:

- one of the two planned questions was never asked, and there was no feedback;
- `end_interview` arrived in the middle of the goodbye, so the call ended in the middle of a word;
- it asked a question and called the tool in the same breath, so nobody could answer;
- it called the tool twice within one second, so a question was skipped without a trace in the transcript;
- asked about the job, it invented a team and promised an answer later;
- after the candidate's own question it said goodbye without asking for the feedback step. It has no way to hang up, so it and the synthetic
  candidate said goodbye to each other for 13 minutes. The limit on the cost ended it, at $1.23.

**Cause.** A tool call is one more thing the model may do at any moment, also while it is speaking. Nothing ties it to "the candidate has answered".
A rule in the prompt ("never call it in the same breath as a question") made it rarer and did not stop it.

**What works.** One tool, `next_step`, and our code decides:

- the plan is a list in our code, and the feedback is one of its steps;
- a step is given out only when the candidate has said something since the last step and since the last question mark (`?` or `՞`); otherwise the
  tool answers "not yet" with the same step again;
- our code makes the last transition too: two quiet seconds after the candidate's question has been answered, it asks for the feedback itself;
- our code ends the call, after three quiet seconds that follow the feedback, or after 90 seconds in any case.

**Test runs need their own limit.** The app's limit ($1.20) is right for a person and far too high for a test that nobody watches: set
`LIVE_MAX_COST=0.25` and `LIVE_MINUTES=5` for a run with a synthetic candidate, and test the ending alone with `LIVE_QUESTIONS=0`.

**It may also skip a tool that it needs.** The voice lesson's question about Ararat, one tool, nothing else to do: on 22 December Gemini Live asked for
the weather in 12 of 12 runs, on 26 December in 3 of 5. Without it, one answer said the opposite of the checked ones, in the same calm voice
(`llms/05_voice/results/v12_realtime_no_tool.json`). If an answer must rest on a tool, our code has to look at the log of calls.

**Two facts about the events that cost time.**

- `input_audio_buffer.speech_started` comes only when the candidate interrupts, not whenever they speak. "Nobody has said anything for 25 seconds"
  therefore has to be judged by the loudness of what we send, or the program asks "are you still there?" in the middle of a long answer.
- Print the tool calls with their times when testing. The skipped question was invisible in the transcript and obvious in `STEP 69 a question`,
  `STEP 70 a question`.
