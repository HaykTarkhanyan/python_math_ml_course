# A web font named "Serif" is never shown

**Symptom.** `@font-face { font-family: Serif; src: ... }` and `font-family: Serif, Georgia, serif`: the page showed Times, without any error, although the file was there.

**Cause.** `serif` is a keyword of CSS, and keywords are not case-sensitive: unquoted `Serif` means "the browser's own serif". `Sans` worked, because the keyword
is `sans-serif`.

**Rule.** Name an own font after its job (`Asked`, `Written`), or put the name in quotes. Look at a screenshot with letters that differ between the two fonts.
