# OpenAlex lists need care without a key, and Google Scholar blocks a headless browser

**Symptom 1.** `fetch_lab_works.py` got HTTP 401 from `api.openalex.org/works`, although the same request worked in curl.

**Cause.** Each option worked alone (filter, 100 per page, cursor paging, abstracts). The script put the `next_cursor` token into the
URL without encoding it. Plain page numbers (`&page=2`) work up to the number of works needed here (249).

**Symptom 2.** Late at night the search tools of the OpenAlex MCP server stopped answering for the agents.

**Cause.** Requests without a key share a small free budget per network and day ($0.10), and the MCP account has its own daily
budget. Four agents that each check open research questions use it up. Single lookups by DOI kept working.

**What to do.** Give agents the order: DOI lookups and the arXiv and PubMed APIs first, OpenAlex searches only where nothing else
does it. The reply of the API offers to make a key when you send it the user's email address: don't, ask the user.

**Symptom 3.** Google Scholar asked for a robot check on the first of eight title searches in headless Chromium. Don't work around
it. The paper stamps were made without a Scholar count, which the `paper-stamp` script allows. The skill's note that Scholar works
"without a captcha" is about the visible Playwright browser.
