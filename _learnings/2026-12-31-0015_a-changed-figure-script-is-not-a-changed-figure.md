# Changing a figure script does not change the figure

**Symptom.** L40, "Search by hand": the text said round 2 keeps 4.4, 5.2 and **6.0**, the picture showed 4.4, 5.2 and **5.8** (labels 11.6 instead of 12). Compile, clipped-slides,
footer and small-text checks were all clean.

**Cause.** The example was changed in `l40_figs.py` (numbers and `check()` calls) and in the `.tex`, but the script was not run again. `check()` guards the numbers *inside the
script*; it cannot see that the PDF on disk is older than the script.

**How it was found.** Only by looking at the rendered page and reading picture and text together.

**Rule.** After the last edit of a figure script, run it before compiling. Quick test for a whole chapter: list every `fig/*.pdf` that is older than its script in `py_src/`.
