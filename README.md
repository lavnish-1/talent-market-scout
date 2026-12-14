# Talent Market Scout

This is a LangGraph agent. You give it a hiring request like "Data Analyst, Bangalore".
It reads real job postings and makes a short talent market brief.

The agent can ask you a question if the request is not clear. It searches a jobs API
using a tool. If it finds too few jobs, it widens the search. At the end it writes a
structured brief. All numbers in the brief are counted by code, not by the model.

## How it works

```mermaid
flowchart TD
    A[intake] --> B[check_clarity]
    B -- unclear --> C[ask_user<br/>interrupt]
    C --> B
    B -- clear --> D[plan_search]
    D --> E[fetch_postings<br/>search_jobs tool]
    E --> F[count_relevant]
    F -- too few, retries left --> G[broaden]
    G --> E
    F -- enough, or retries used up --> H[prepare_analysis]
    H -- Send per batch --> I[extract_batch x N<br/>parallel]
    H -- nothing to analyse --> J
    I --> J[write_brief]
    J --> K([END])
```

Steps in the graph:

- check_clarity: the model reads the request. It says "clear", or gives 1 to 3 questions.
- ask_user: pauses the run with `interrupt()`. The CLI shows the questions and continues with `Command(resume=answer)` on the same `thread_id`. A `MemorySaver` keeps the state. Max 2 rounds. After that the agent goes on and writes down its guess.
- plan_search: the model gives title variants, location, date window and pages (structured output).
- fetch_postings: the model has a `search_jobs` tool and picks the calls. Then the code adds any search that the plan needs but the model skipped, so broadening really widens the search.
- count_relevant and routing: this is the second routing decision. If there are fewer than 25 relevant and recent postings, and retries are left (max 2), it goes to broaden. Broaden doubles the date window, adds a page, and on the second retry makes the location wider.
- prepare_analysis: removes postings that do not match the titles or are too old, and limits the volume.
- extract_batch: the model only reads the postings (skills, seniority, work mode). Up to 200 postings go in one call. More than 200 are split in batches of 50 and run in parallel with LangGraph `Send`. A failed batch is tried one more time, then reported.
- write_brief: code makes a facts table (counts, shares, pay numbers, confidence). The model writes the summary, insights and recommendations by pointing to fact ids. Code adds the numbers and the High/Medium/Low confidence.

### Design rules

- Code counts, the model reads. Counts, percentages, pay median, recency and confidence all come from `scout/analysis.py`. If an insight points to a fact that does not exist, it is dropped. If a number in the text matches no computed fact, it is flagged in the run notes.
- Only well supported facts are used. A fact with fewer than 3 postings is not given to the model as an insight. (Pay disclosure is the one exception, because "almost nobody shows pay" is also a finding.) The run notes say how many facts were held back.
- Outlook rules. The hiring outlook cannot depend on employment type or pay facts, because these do not tell how hard a role is to fill. If the model uses them anyway, code ignores them and writes a note.
- Confidence is rule based. High needs at least 8 postings and 40% share. Medium needs at least 3 postings and 15%. If the sample is under 20 postings, the max is Medium. The outlook confidence comes from the facts it uses.
- Failures do not crash the run. API errors, bad model output, empty results and bot screens all end in a brief, and the run notes say what was missing.
- Keys are not leaked. Jooble puts the key in the URL, so the client never prints a URL or the raw error text.

## Setup

Tested with Python 3.14.4 on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # then put your keys in .env (never commit it)
```

`.env` needs `GOOGLE_API_KEY` (Gemini, from Google AI Studio) and `JOOBLE_API_KEY`
(free, from https://jooble.org/api/about). Jooble keys work only for the country site that
gave them. Set `JOOBLE_BASE_URL` to that site (for example `https://in.jooble.org/api`).
`GEMINI_MODEL` is `gemini-3.5-flash-lite` by default.

## Run

```bash
python -m scout.cli "Data Analyst" "Bangalore" --save samples/data_analyst_bangalore
```

If the request is not clear, the run stops and asks questions in the terminal:

```bash
python -m scout.cli "Engineer" "Bangalore" --save samples/ambiguous_engineer_bangalore
```

Tests (no keys and no internet needed. They use a fake model and a fake jobs API):

```bash
pytest -q
```

## Samples

Important: these samples are not live runs. During my final testing, Jooble's Cloudflare
bot screen started to answer every API call from scripts with HTTP 403 (HTML "Just a moment" page).
The same site worked fine in my normal browser. I sent a support ticket to Jooble, but I got
no reply before the deadline.

So the samples use cached real Jooble responses that I saved earlier, when the API still worked.
The model part (clarify, plan, read, write) ran live with Gemini. Only the job data was replayed.
Each brief that has data says this in its last run note ("0 search calls answered live, 2 replayed from cache"). The zero-postings sample shows the 403 errors in its run notes.

The samples:

- `samples/data_analyst_bangalore.*`: a clear request. No pause. It broadens once because only 20 relevant postings were found.
- `samples/ambiguous_engineer_bangalore.*`: an unclear request ("Engineer, Bangalore"). The agent pauses and asks questions. I answered "Data Analyst" and it continued. The `.transcript.txt` file shows the pause and the answer.
- `samples/edge_case_zero_postings.*`: an edge case. The block gave 0 postings, so the agent broadened 2 times and then wrote an honest brief with no outlook. It did not invent anything.

Each sample has `.json` (the structured brief), `.md` (readable brief) and `.transcript.txt`.

About the quality of the samples: the briefs are thin. Job snippets from Jooble are only about 300
characters, so skills are found in only some postings. Also the model does not read exactly the same
way each time. The two runs on the same cached data found skills in 6 and 11 of 29 postings.
The brief shows this in its coverage note, and most skill insights are tagged Low.

## Known limitations

- Short snippets. About 300 characters per posting, so skill counts are lower bounds. Most skill facts are Low. A next step is to fetch full job descriptions.
- Extraction changes between runs. The reading step is not fully the same each time. A next step is to run it more than once and keep only skills that appear every time.
- Postings show demand, not supply. The hiring outlook uses postings only, and the brief says that.
- One country site per key. An India key gives nothing for US places like Texas. Region-aware keys are the next step.
- Title match is simple. It checks shared words, so a generic word like "engineer" matches too much.
- Recommendations are not filtered like the outlook. Some can be weak, for example one based on employment type.
- Bot screen on the API. Jooble is behind Cloudflare, which can send an HTML 403. The client retries, then stops calling for 2 minutes so it does not make the block worse. The run notes show this.

## Why there is no hosted deployment

I did not deploy this as a public web app. A hosted version needs my Gemini and Jooble keys
on a server, and then strangers could use my API quota (and my cost). It also would not fix
the Jooble bot screen problem. The agent is made to run from the CLI, with the keys in a local
`.env` file. A next step would be a small app with a login or rate limit in front of it.

## Layout

```
scout/graph.py        the graph, nodes and routing
scout/analysis.py     all numbers: recency, pay, skills, confidence, facts
scout/schemas.py      Pydantic models for every structured model output
scout/state.py        typed state and the de-duplicating reducer
scout/providers/      Jooble client: cache, retries, cleaning
scout/tools.py        search_jobs, the tool the model can call
scout/cli.py          pause/resume runner and --save
tests/                offline tests (27)
explore_jooble.py     small helper I used to try the Jooble API once
seed_cache.py         loads a saved real Jooble response into the cache
```
