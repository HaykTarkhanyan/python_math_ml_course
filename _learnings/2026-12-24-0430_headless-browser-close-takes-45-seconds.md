# Closing a headless browser from Playwright took 45 to 60 seconds, the checks 2

**Symptom.** `medical_ai/tools/check_pages.py` needed 84 s for two small pages. The machine was busy, so the load looked like
the reason.

**Cause.** Timing each stage showed something else:

| Stage | Time |
|---|---|
| start the driver | 3 to 9 s |
| launch, load, check one page with 5 demos | 2.2 s |
| `browser.close()` | 45.6 s with headless Chromium, over 60 s with Edge |

Playwright waits until its temporary profile folder is deleted, and Windows releases those files slowly.

**What works.** Print the results, then end the script's own child processes with `psutil` (found through
`Process().children(recursive=True)`, never by name) and leave with `os._exit`. The profile folder of that run is written to a
small list in the temp folder, and the next run deletes it. Two pages now take 5 to 9 s, with every check still in place.

**Also learned.**

- The Python Playwright of 3.14 asks for a Chromium revision that is not installed. An older `chromium_headless_shell-*` under
  `~/AppData/Local/ms-playwright` works through `executable_path`, so no download is needed.
- Measure the stages before blaming the load or dropping checks.
- A throwaway script can loop for ever: an agent's search script ran for 90 minutes on an empty JSON result and took one core.
  Give every such script a limit (`timeout 30 ...`).
