# Talent Market Scout: write-up

## What I built

A LangGraph agent. You give it a role and a place, like "Data Analyst, Bangalore". It reads real job postings and writes a short brief for a hiring manager.

The steps are: check if the request is clear, ask a question if it is not, plan the search, fetch postings with a tool, check if there are enough, widen the search if not, read the postings in batches, and write the brief.

The main idea is simple. The model reads and writes words. The code counts. Every count, percentage, pay number and High/Medium/Low tag is made in `scout/analysis.py`. The model only points to a fact in a table, and the code adds the number. If the model points to a fact that does not exist, it is dropped. If a number in the text does not match any fact, the run notes flag it.

There are two routing decisions. First: is the request clear? Second: are there enough recent postings? If there are fewer than 25, the agent broadens the search, at most 2 times. Broadening makes the date window bigger, adds a page, and on the second try makes the location wider. If there are more than 200 postings, they are split in batches of 50 and read in parallel with `Send`.

## Asking the user

`ask_user` uses `interrupt()` to ask 1 to 3 questions. The CLI continues with `Command(resume=answer)` on the same `thread_id`. A `MemorySaver` keeps the state. `interrupt()` runs its node again from the start when resumed, so nothing with side effects is placed before it. After 2 rounds of questions the agent stops asking, goes on with its best guess, and writes the guess in the run notes. So a vague answer cannot make a loop.

## What can go wrong, and what the agent does

- The jobs API gives HTTP 403 with a Cloudflare page. This happened in my testing. The agent retries with pauses, then stops calling for 2 minutes. The run goes on with what it has, and the notes say so.
- Timeouts, 429 and 5xx errors are retried with backoff. 4xx errors stop at once. The key is in the URL, so the URL and raw error text are never printed.
- The model skips the tool or some pages. The code adds the searches the plan needs.
- The model gives bad output. One retry per batch, then it is reported as unread. If writing fails, the brief shows the computed facts.
- Too few postings or none. The brief is honest, has no outlook, and the notes say what was tried.
- Old, duplicate or messy postings. Old ones are filtered, duplicates are removed, and HTML is cleaned.
- Thin evidence. Confidence follows fixed rules and is capped for small samples. Snippets are only about 300 characters, so skill counts are lower bounds. The brief says this.

## What I tried to improve

My first sample briefs had weak insights, like "Wipro appears as an employer (2 of 29)". The outlook also used employment type, which says little about how hard a role is to fill. I made two fixes with tests. Facts backed by fewer than 3 postings are not given to the model as insights. The outlook cannot use employment-type or pay facts. I broke the code on purpose to check each test fails. The briefs are cleaner now, but still thin. The real limit is the short snippets, and the reading step changes a little between runs.

## Samples and deployment

Jooble's bot screen started to block script calls during my final testing. My browser still worked. I sent a support ticket and got no reply in time. So the samples use cached real Jooble responses, and the README and each brief say so. The model part ran live. I did not deploy a public app, because strangers could use my Gemini and Jooble API quota.

## What I would do next

1. Use full job descriptions. Snippets are too short for good skill analysis.
2. Support more countries. A Jooble key works only for the country site that gave it.
3. Better title matching. Words like "engineer" match too much now.
4. Add data about candidates. Postings show demand only.
5. Measure the reading accuracy with a small labelled set, and use a SQLite checkpointer so paused runs survive a restart.
