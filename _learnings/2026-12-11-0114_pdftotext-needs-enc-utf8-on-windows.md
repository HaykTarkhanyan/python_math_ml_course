# pdftotext on Windows writes Latin-1 unless given `-enc UTF-8`

**Symptom.** Counting Armenian letters in the text layer of an armstat yearbook PDF gave 0 Armenian and 0 Cyrillic
letters for a file that has both (2026-12-11, `99563658.pdf`, 2025 yearbook):

```
pdftotext -layout 99563658.pdf out.txt            -> armenian 0     cyrillic 0     latin 4579
pdftotext -enc UTF-8 -layout 99563658.pdf out.txt -> armenian 5211  cyrillic 4784  latin 4579
```

**Cause.** Poppler's `pdftotext` defaults to Latin-1 output on Windows, and every character outside it is dropped
or replaced. The Latin letters survive, so the output looks plausible.

**Consequences.** Without `-enc UTF-8` a good Unicode text layer looks broken. That is the exact opposite of the
real finding it nearly hid: the 2012 yearbook's text layer really has 0 Armenian letters, because it uses an old
8-bit font (Armenian comes out as "Ð³Û³ëï³ÝÇ"), and that one is the video 13 cold open
(`llms/VISION_DOCS_PLAN.md`). Always pass `-enc UTF-8` before judging an Armenian or Cyrillic text layer, or read
it with PyMuPDF in Python, which returns str.
