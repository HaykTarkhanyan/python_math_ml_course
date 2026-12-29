# A web font named `Serif` is never used

**Symptom** The new website designs loaded an own font (`@font-face { font-family: Serif; ... }`, then `font-family: Serif, serif`), but the
headings looked like Times. No error anywhere; it showed only in the screenshots, for eight designs at once.

**Cause** Unquoted, `Serif` is the generic keyword `serif` (keywords ignore case), so the browser takes its default serif and never looks at the
`@font-face`.

**Fix** Give the family a name that is no CSS keyword (`Book`), and check it in the browser instead of by eye:
`[...document.fonts].filter(f => f.family === "Book").map(f => f.status)` has to say `loaded`.
