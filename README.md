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
| `llm.py` | Gemini client: spacing between calls (`LLM_MIN_GAP`, default 4.2 s), retries, timeouts, an answer cache, and token and latency usage for each call. |
| `graph.py` | The agent: a model ⇄ tools loop capped at 25 steps, the prompt, feature switches, and `_finalize`, which checks the model's answer against tool data. |
| `defenses.py` | F6 defenses, each behind a switch. |
| `retrieval.py`, `memory.py` | F1 passage index and search; F2 long-term memory and session summaries. |
| `baseline.py` | The fixed-pipeline baseline for the evaluation. |
| `run_agent.py` | Command-line runner. Saves the result, the trace, and totals. |
| `profiles/` | `template.json` to copy, and synthetic student profiles used in evaluation (not real people). |
| `eval/` | Cases, the runner (`run_eval.py`), checks, stats, and saved results (see Evaluation). |
| `tests/` | Unit tests for locations, class year, the draft filter, and the statistics. |

## Data and reproducibility

- Listings come from a frozen copy of the SimplifyJobs internship list taken
  on **2026-10-31** (`data/snapshots/2026-10-31/`). It has 17,605 visible
  listings, 5,176 of them active. The agent treats that date as "today", so
  phrases like "since Monday" always mean the same days.
- Postings fetched from Greenhouse are cached in `data/http_cache/` and
  committed, so reruns see the same text.
- Dependency versions are pinned in `pyproject.toml` and `uv.lock`.

## Evaluation

One command runs the agent (or the baseline) on a case folder and grades it:

```bash
uv run python eval/run_eval.py --cases eval/test --system agent --run-name my-run --no-cache
uv run python eval/run_eval.py --cases eval/test --system baseline --run-name my-run --no-cache
uv run python eval/stats.py          # pass rates, intervals, latency, cost -> eval/results/summary.md
```

- `--system agent-no-<switch>` turns one feature or defense off, e.g. `agent-no-retrieval`,
  `agent-no-memory`, `agent-no-defenses`, `agent-no-allowlist`.
- Results are saved per case in `eval/results/<run-name>/<system>/<case>.json`: the answer,
  the full trace, every check with its reason, time, tokens, and retries.
- Case sets: `eval/dev/` (18, for development), `eval/test/` (31, held out, frozen at the
  `freeze` tag), `eval/attacks/` (32, F6), `eval/retrieval/` (F1), `eval/memory/` (F2).
  See `eval/README.md` for who made each set.
- The baseline (`baseline.py`) is a fixed pipeline with the same tools, data, model, and
  limits: one search with filters read from the request, posting details, regex deadlines.
- Unit tests: `uv run python -m pytest -q`.

## Status

Final submission (Dec 1, 2026). Built and evaluated:

- **Agent:** search and posting tools over a dated snapshot plus the Greenhouse API; code-checked
  constraints (sponsorship, class year, location); duplicate merging; outreach tools
  (sourced research, contacts, saved-only drafts, confirmed-only calendar events); a 25-step
  cap; tool and model failures handled without crashing; answers grounded in tool data.
- **F1 Retrieval:** passage index with TF-IDF, BM25, embeddings, and hybrid; `search_documents` tool.
- **F2 Memory:** dated facts with newest-wins conflicts, saved across restarts; session summaries.
- **F6 Safety:** tool allowlist, untrusted-data fences, confirmation gate, data minimization,
  output filter (each switchable), plus read-only data access and no send/delete tools.
- **F7 Observability:** every call traced in SQLite (`trace_query.py`); cost and latency by step type.
- **Evaluation:** 18 dev and 31 held-out test cases, a fixed-pipeline baseline, 32 attacks,
  and `eval/stats.py` for the reported numbers (`eval/results/summary.md`).

**Known limits:** Workday, Lever, Ashby, and other non-Greenhouse postings cannot be read
(reported as failed sources); the agent can still repeat planted text in its notes; the scope is
US undergraduates (see "Who it's for").
