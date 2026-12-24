# Free Colab: one CPU machine at a time, and a T4 can be missing for an hour

**Symptom.** On 24 Dec 2026 `colab new --gpu T4` answered "Service Unavailable" on every one of about 30 tries between 18:34
and 19:15. A plain CPU machine was refused too, with "Precondition Failed", because another session already had one.

**Cause.** Two different limits. "Precondition Failed" means our account's slots are taken: one CPU machine plus one GPU
machine worked side by side, a second CPU machine did not. "Service Unavailable" means Colab has no T4 to give.

**A trap in the retry script.** `while pgrep -f "step1.sh"; do sleep 5; done` never ended: run through `bash -lc "..."`, the waiting
shell has the pattern in its own command line and finds itself. Wait on a file or a process id instead.

**Consequences.** Never plan a class around getting a T4 at that moment. Give the notebook a path without a GPU, and check
which slots other sessions hold (`colab sessions`) before asking for one.
