# sed and Bash heredocs turn a written `\r\n` or `\\n` into a real line break

**Symptom.** A Python edit script written through the Bash tool breaks with
`SyntaxError: unterminated string literal`, or its `assert old in text` fails and nothing is written. Hit three times
in the 2026-12-02 to 12-11 session: twice in edit scripts for the RAG decks (the asserts failed silently and wrote
nothing), once on 2026-12-11 when `sed -i 's/.../"\\r\\n" in raw/'` was meant to add a CRLF check to a script:

```
raw = p.read_bytes().decode("utf-8"); crlf = "
" in raw; t = raw.replace("
", "
")
```

**Cause.** The escape is processed one layer before Python sees it: sed's replacement text turns `\\n` into a newline,
and an unquoted or double-quoted heredoc does its own backslash handling. The Python string literal arrives split
across lines.

**Fix that worked.**
- Write the script with the Write tool, and change it with the Edit tool, never with `sed` or a heredoc when it
  contains backslash escapes.
- Inside the script, build control characters without backslashes: `CR, LF = chr(13), chr(10)`.
- When a file must keep its line endings, read bytes and normalise for matching:
  `raw = p.read_bytes().decode("utf-8"); crlf = (CR + LF) in raw; t = raw.replace(CR + LF, LF)`, then write back
  with `t.replace(LF, CR + LF) if crlf else t`. `Path.read_text()` silently turns CRLF into LF, so a plain
  read-replace-write rewrites every line ending in the file (the plan page `llms/TWO_STREAMS_PROPOSAL.html` is CRLF).
