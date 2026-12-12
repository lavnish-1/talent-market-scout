# Talent Market Scout

A LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into a short,
evidence-backed talent market brief built from real job postings.

It asks a clarifying question when the request is ambiguous, searches a live jobs API
through a tool the model can call, widens the search when it finds too little, and
writes a structured brief in which **every number is computed in code, not by the model**.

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

| Step | What it does |
|---|---|
| `check_clarity` | The model reads the request and returns a structured verdict: clear, or 1-3 questions. |
| `ask_user` | Pauses the run with `interrupt()`. The CLI shows the questions and resumes with `Command(resume=answer)` on the same `thread_id`, backed by a `MemorySaver` checkpointer. At most 2 rounds; after that the agent proceeds and records its assumption. |
| `plan_search` | Structured output: title variants, location, date window, pages. |
| `fetch_postings` | The model is bound to a `search_jobs` tool and chooses the calls. The code then adds any (title, page) the plan requires but the model skipped, so broadening really widens the search. |
| `count_relevant` + routing | Second routing decision: fewer than 25 relevant, recent postings and retries left (max 2) means `broaden`, which doubles the date window, adds a page, and on the second retry widens the location. |
| `prepare_analysis` | Drops postings that do not match the titles or are outside the date window; caps volume. |
| `extract_batch` | The model only **reads** postings (skills, seniority, work mode). Up to 200 postings go in one call; above that they are split into batches of 50 and run in parallel with LangGraph's `Send`. A failed batch is retried once, then reported. |
| `write_brief` | Code builds a facts table (counts, shares, pay statistics, confidence). The model words the summary, insights and recommendations by citing fact ids; the code attaches the numbers and the High/Medium/Low confidence. |

### Design rules

- **Code counts, the model reads.** Counts, percentages, pay medians, recency and confidence tags come from `scout/analysis.py`. An insight that cites an unknown fact is dropped, and any number in the prose that matches no computed fact is flagged in the run notes.
- **Confidence is rule-based**: High needs at least 8 postings and 40% share; Medium at least 3 and 15%; samples under 20 postings are capped at Medium. The hiring outlook's confidence is derived from the facts it cites.
- **Failures degrade, they do not crash.** API errors, malformed model output, empty results and bot screens all end in a brief whose run notes say what was missing.
- **Secrets never leak.** Jooble puts the key in the URL, so the client never prints a URL or raw exception text.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # then put your keys in .env (never commit it)
```

`.env` needs `GOOGLE_API_KEY` (Gemini, from Google AI Studio) and `JOOBLE_API_KEY`
(free, from https://jooble.org/api/about). Keys are issued per country site; set
`JOOBLE_BASE_URL` to the site that issued yours (for example `https://in.jooble.org/api`).
`GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`.

## Run

```bash
python -m scout.cli "Data Analyst" "Bangalore" --save samples/data_analyst_bangalore
```

If the request is ambiguous the run pauses and asks questions in the terminal:

```bash
python -m scout.cli "Engineer" "Karnataka" --save samples/ambiguous_engineer_karnataka
```

Tests (no keys or network needed; a fake model and a fake jobs API are used):

```bash
pytest -q
```

## Samples

<!-- Fill in after the final live runs: which sample came from live API calls and which
     was replayed from cached real responses (each brief's run notes say so). -->

## Known limitations

- **Short snippets.** Jooble returns about 300 characters per posting, so skill counts are lower bounds. The brief says so in its coverage note, and most skill facts end up tagged Low.
- **Postings show demand, not supply.** The hiring outlook is a judgement from postings only, and says so.
- **One country site per key.** An India key returns nothing for US locations. Region-aware keys are the next step.
- **Title relevance is a token-overlap check.** Very generic words such as "engineer" over-match.
- **Bot screen on the API.** Jooble sits behind Cloudflare, which can answer with an HTML 403. The client retries, then stops calling for two minutes so it does not make the block worse, and the run notes record it.

## Layout

```
scout/graph.py        the graph, nodes and routing
scout/analysis.py     all numbers: recency, pay, skills, confidence, facts
scout/schemas.py      Pydantic models for every structured model output
scout/state.py        typed state and the de-duplicating reducer
scout/providers/      Jooble client: cache, retries, normalisation
scout/tools.py        search_jobs, the tool bound to the model
scout/cli.py          pause/resume runner and --save
tests/                offline tests
```
