# On a loaded laptop, starting Python costs more than the experiment

**Symptom.** Six trainings of a 16-number toy encoder timed out at 75 s, twice, with nothing printed. The obvious fixes (vectorise the data, one thread
instead of two, fewer epochs, run two sweeps side by side) did not help.

**Cause.** Measured with a profile script while four builders and another session's video jobs kept the CPU at 100% and left 1.8 GB of RAM free:

| step | time |
|---|---|
| `import torch, sklearn` | 37.9 s |
| first training (loads the optimiser) | 15.6 s |
| every further training of 20 steps | 1.0 s |

Every new process paid 50 s before it did anything. Running more of them in parallel made each one slower.

**What worked.** One background process that imports everything once and then runs every new `q/NAME.py` it finds, writing `q/NAME.out` line by line (flush). Seven sweeps
later the start-up had been paid once. It ends by itself after an idle hour.

**Rule.** Before splitting or parallelising a slow script, time the import, the first call and the tenth call separately. If the start dominates, keep one process alive.
