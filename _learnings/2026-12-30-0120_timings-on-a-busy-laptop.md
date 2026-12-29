# Timings on a busy laptop looked like results: three runs of the same measurement

**Symptom.** GPT-2 small, one new token after 1,000 tokens, without and with a KV cache (`llms/12_transformers_in_the_world/py_src/kv_cache_figs.py --gpt2`):

| run | what else ran | threads | without | with | 40 tokens |
|---|---|---|---|---|---|
| 29 Dec 21:13 | three agents, LaTeX | 4 | 7,696 ms | 1,468 ms | 89.6 s / 30.7 s |
| 30 Dec 00:45 | one agent training | 2 | 4,255 ms | 117 ms | 54.1 s / 7.5 s |
| 30 Dec 01:10 | nothing | 2 | 2,065 ms | 89 ms | 26.0 s / 1.7 s |

The first run already took the fastest of 4 and 8 tries. The curve gave it away: the cached time jumped between 82 and 1,468 ms with no trend.

**Cause.** The fastest of several tries only helps when some tries are undisturbed. With 4 threads on a busy machine, every small pass waits for its slowest
thread, so none was.

**Consequences.** Measure when nothing else runs, with 1 or 2 threads, and look at the shape of the curve before quoting a number. Let the slide read its
numbers from a generated file (`LLM6_kv_numbers.tex`), so that a new measurement needs only a recompile. Counts (tokens computed: 8,780 against 239) do not
depend on the machine.

**Also.** `(Get-CimInstance Win32_Processor).LoadPercentage` said 100% while the machine was about 25% busy: it measured the start of PowerShell itself.
Compare the CPU seconds of all processes over a few seconds instead.
