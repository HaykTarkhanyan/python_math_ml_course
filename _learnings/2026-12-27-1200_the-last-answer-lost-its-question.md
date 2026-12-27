# An answer given while the time ran out was not judged

**Symptom.** In a real live call (5 minutes, synthetic candidate) the review said "missing" for a point the candidate had made word for word: train on
the past, test on a later period, use only features known at the time.

**Cause.** The clock called `Plan.skip_to_feedback()` while the candidate was still talking. That set `question_id = None`, and the recognizer's text arrived
after it. The line was saved without a question, so `checks.py` never showed it to the model. The transcript of an answer always comes later than the
sound, so everything that happens "now" can overtake it.

**Fix.** `skip_to_feedback()` keeps the question that is being talked about. Tests in `test_plan.py` and `test_live.py`.

**How it was found.** Not by the 127 tests, all green, but by reading the review of one real call next to its transcript. A verdict that looks strict is worth
comparing with what was said before blaming the model: here the model was right, it had not been given the sentence.
