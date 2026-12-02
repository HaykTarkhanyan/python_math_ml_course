# A brace group right after a Beamer frame title becomes the subtitle

**Symptom.** Three new frames in deck 09 rendered their first paragraph in small blue text under the title, like a
subtitle. No error, no warning, and the clipping and footer detectors did not flag it. Found only on a contact sheet.

**Cause.** `\begin{frame}{Title}{Subtitle}` takes an optional second brace group as the subtitle. A frame body that
starts with a size group is read as that argument:

```latex
\begin{frame}{The obvious merge: take turns}
  {\small Take the first chunk from one list, ...}     % <- this became the subtitle
```

It happened exactly where an earlier layout fix had deleted a `\vspace{0.2em}` line to save room, so the `{\small`
moved up to directly follow the title.

**Fix.** Put anything before the group: `\vspace{0.1em}` on its own line, or start the paragraph with plain text.

**Check.** `grep -n -A1 "begin{frame}" deck.tex | grep -E "^[0-9]+-\s+\{"` lists every frame whose first line opens
a brace group. Run it after removing vertical space at the top of frames.
