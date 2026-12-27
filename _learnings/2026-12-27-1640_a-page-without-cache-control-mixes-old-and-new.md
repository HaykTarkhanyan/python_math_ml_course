# After an update the browser went on using an old script

**Symptom.** A new button in the menu was missing in a check with the browser, although the file on the server had it and the page had been reloaded. The new
style sheet was there, the old `app.js` too.

**Cause.** `StaticFiles` sends `ETag` and `Last-Modified`, but no `Cache-Control`. Without it a browser decides by itself how long a file is good, often for hours,
and JavaScript modules are not asked for again on an ordinary reload. After a deploy people would have had a mixture of old and new modules.

**Fix.** `Cache-Control: no-cache` for the page and its files (`PageFiles` in `interview_app/main.py`). The name is misleading: the browser keeps the file, but asks
every time whether it has changed, and usually gets an empty 304. A test in `test_accounts.py` holds on to it.

**Still possible.** Whoever opened the site before this fix may have to press Ctrl+F5 once.
