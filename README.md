# Internship Pipeline and Outreach Agent

CIS 1990 final project. Given a student profile and a request such as
"new software or ML internships posted since Monday that fit me", the agent
searches a dated snapshot of internship listings, reads job postings, and
returns a ranked list. Each role comes with its apply link, deadline, the
reason it fits, and its key requirements. Links and deadlines are copied in
code from what the tools returned, so the model cannot invent them.

The model is Gemini (free tier) through `llm.py`. The agent loop is a
LangGraph graph, and the listings are stored in SQLite.

## Who it's for

US-based **undergraduates** (freshman to senior) looking for **Summer 2027** internships,
including students who **need visa sponsorship**. Graduate students and non-US job
markets are out of scope for now: the class-year check assumes an undergraduate, and
"sponsorship" means US work sponsorship. A profile outside this scope still runs, with a
warning.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Gemini API key.

```bash
uv sync                      # install pinned dependencies from uv.lock
cp .env.example .env         # then put your GEMINI_API_KEY in .env
uv run python db.py          # build data/agent.db from the 2026-10-31 snapshot
```

## Set up your profile

The agent reads one JSON file describing the student. Copy the template, fill it in,
and pass it with `--profile`:

```bash
cp profiles/template.json profiles/me.json
uv run python run_agent.py "software internships that fit me" --profile profiles/me.json
```

The profile is checked before any model call (`student_profile.py`). A missing or
malformed required field stops the run with a message naming the field.

| Field | Required | Form | What the agent does with it |
|---|---|---|---|
| `graduation` | yes | text with a year, e.g. `"May 2029"` | Class-year check: compared with graduation years stated in a posting |
| `needs_sponsorship` | yes | `true` / `false` | Sponsorship check: `false` always passes; `true` uses the posting text, then the SimplifyJobs field, else "unknown" |
| `preferred_locations` | yes (may be `[]`) | list of places | Location check and default search places. Each place can be a **city** (`"Seattle"`, `"New York"`, `"NYC"`), a **US state** (`"California"`, `"CA"`), a **country** (`"Canada"`, `"USA"`), or `"Remote"` (remote in the US). See `locations.py`. |
| `target_roles` | yes | non-empty list, e.g. `["software engineering"]` | Default search categories when the request doesn't name one |
| `projects` | yes (may be `[]`) | list of `{"name", "summary"}` | Fit reasons must name one of these; outreach drafts may mention them |
| `skills` | no | list | Fit reasons and drafts |
| `degree` | no | e.g. `"Bachelor's"` | Scope check (a graduate degree gives a warning) |
| `class_year` | no | e.g. `"sophomore"` | Context for the model |
| `contacts` | no | list of `{"name", "company", "role", "email", "last_contact", "note"}` | `suggest_contacts` and follow-up drafts. Emails are never returned by tools and are redacted in saved traces. |

**Privacy:** the whole profile is sent to Gemini at every step, contacts included. The
evaluation uses only synthetic profiles in `profiles/`, with `example.com` addresses.

## Running

```bash
uv run python run_agent.py "quant internships in NYC"
uv run python run_agent.py "SWE internships in New York" --profile profiles/sample_student.json
```

Each run prints a report and saves `runs/<timestamp>.md` (readable) and
`runs/<timestamp>.json` (the result plus a full trace of every model and tool
call, with tokens and timing).

- Set `LLM_CACHE=0` to skip saved model answers (use this for evaluation runs).
- Set `GEMINI_MODEL` to fix the model name. The default is `gemini-flash-lite-latest`.

## Files

| File | Role |
|---|---|
| `sources.py` | External data: the SimplifyJobs snapshot, and Greenhouse postings fetched through a disk cache (`data/http_cache/`). |
| `db.py` | Loads the snapshot into a SQLite `listings` table. |
| `tools.py` | The agent's tools: `search_listings` (filters, merges duplicate listings) and `get_job_detail` (Greenhouse postings, including company-site `gh_jid` links). Registers the outreach tools. |
| `outreach.py` | Outreach tools: `research_company` (sourced claims), `suggest_contacts`, `draft_followup` (saves only, never sends), `add_event` (writes only when confirmed). |
| `constraints.py` | Sponsorship, class-year, and location checks in code: pass / fail / unknown, with evidence. |
| `locations.py` | One matcher for cities, states, countries, and Remote, shared by search and the location check. |
| `student_profile.py` | Checks a profile before a run (required fields, scope warnings). |
| `traces.py`, `trace_query.py` | Every model and tool call saved to `data/traces.db`, and a script to search it. |
| `llm.py` | Gemini client: throttling (4.2 s between calls), retries, timeouts, an answer cache, and token and latency usage for each call. |
| `graph.py` | The agent: a model ⇄ tools loop capped at 25 steps, plus `_finalize`, which checks the model's answer against tool data. |
| `run_agent.py` | Command-line runner. Saves the result, the trace, and totals. |
| `profiles/` | `template.json` to copy, and synthetic student profiles used in evaluation (not real people). |
| `eval/dev/` | Development cases (see below). |

## Data and reproducibility

- Listings come from a frozen copy of the SimplifyJobs internship list taken
  on **2026-10-31** (`data/snapshots/2026-10-31/`). It has 17,605 visible
  listings, 5,176 of them active. The agent treats that date as "today", so
  phrases like "since Monday" always mean the same days.
- Postings fetched from Greenhouse are cached in `data/http_cache/` and
  committed, so reruns see the same text.
- Dependency versions are pinned in `pyproject.toml` and `uv.lock`.

## Evaluation (in progress)

Each case in `eval/dev/` is a JSON file with a request, a profile, the
snapshot date, and the expected properties of a correct answer. Examples:
listing IDs that must or must not appear, the expected deadline per listing,
and no invented links. Current dev cases:

- `dev_001`: location aliasing ("New York" vs "NYC") and grounding.
- `dev_002`: a posting with no stated deadline must be reported as "none stated".
- `dev_003`: a Workday listing the detail tool cannot read must be reported as
  a failed source, and sponsorship must be "unknown", not assumed.

A held-out test set (25+ cases), a baseline, and a scoring script are planned.

## Status

**Built:**
- data loading and search
- Greenhouse posting details
- the agent loop with a step cap
- grounding checks in code
- tool and model failures handled without crashing
- per-run traces with tokens, latency, and wait time

**Planned:**
- `check_constraints` (sponsorship, term, and degree: pass / fail / unknown)
- removing duplicate listings
- Lever and Ashby posting details
- `research_company`, `suggest_contacts`, `draft_followup`, `add_event`
- features: F6 Safety, F1 RAG, F2 Memory, F7 Observability
- the evaluation runner, a baseline, and statistics

**Known issues** (from dev runs in `runs/`):
- The agent usually searches only once and fetches details for few listings.
- Some fit reasons are weak.
- Greenhouse jobs linked from company sites (`?gh_jid=`) are not detected as Greenhouse.
- Workday postings cannot be read.
