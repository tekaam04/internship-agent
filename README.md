# Internship Pipeline and Outreach Agent

A personal agent for finding internships. Give it a request such as
"new software or ML internships posted since Monday that fit me". It searches the
SimplifyJobs internship list, reads the job postings, and returns a ranked list. Each
role comes with its apply link, deadline, the reason it fits you, and its key
requirements. Links and deadlines are copied in code from what the tools returned, so
the model cannot invent them.

The model is Gemini (paid tier) through `llm.py`. The agent loop is a LangGraph graph,
and the listings are stored in SQLite.

It is built for a US-based **undergraduate** looking for **Summer 2027** internships,
including one who **needs visa sponsorship**. The class-year check assumes an
undergraduate, and "sponsorship" means US work sponsorship.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Gemini API key.

```bash
uv sync                      # install pinned dependencies from uv.lock
cp .env.example .env         # then put your GEMINI_API_KEY in .env
```

## Your profile

The agent reads one JSON file describing you. Copy the template, fill it in, then
rebuild the passage index so your projects are in it:

```bash
cp profiles/template.json profiles/me.json
uv run python retrieval.py build
```

`profiles/me.json` is the default profile and is never committed (`.gitignore`). Use
`--profile` to pick a different file. The profile is checked before any model call
(`student_profile.py`): a missing or malformed required field stops the run with a
message naming the field.

| Field | Required | Form | What the agent does with it |
|---|---|---|---|
| `graduation` | yes | text with a year, e.g. `"May 2029"` | Class-year check: compared with graduation years in a posting ("graduating in 2028"), and with class standing ("rising senior", "junior or senior standing"), worked out from this date and the role's term |
| `needs_sponsorship` | yes | `true` / `false` | Sponsorship check: `false` always passes; `true` uses the posting text (opened in the run or saved by the daily scan), then the SimplifyJobs field, else "unknown". With `true`, search leaves out roles whose posting refuses sponsorship. |
| `preferred_locations` | yes (may be `[]`) | list of places | Location check and default search places. A **city** (`"Seattle"`, `"NYC"`), a **US state** (`"California"`, `"CA"`), a **country** (`"Canada"`), or `"Remote"` (remote in the US). See `locations.py`. |
| `target_roles` | yes | non-empty list, e.g. `["software engineering", "computer vision"]` | A general request searches each of these that fits it (see [Running](#running)) |
| `projects` | yes (may be `[]`) | list of `{"name", "summary"}` | Fit reasons must name one of these; outreach drafts may mention them |
| `skills` | no | list | Fit reasons and drafts |
| `degree` | no | e.g. `"Bachelor's"` | Scope check (a graduate degree gives a warning) |
| `class_year` | no | e.g. `"sophomore"` | Context for the model |
| `contacts` | no | list of `{"name", "company", "role", "email", "last_contact", "note"}` | `suggest_contacts` and follow-up drafts. Emails are never shown to the model and are removed from saved traces. |

**Privacy:** your whole profile is sent to Gemini at every step, contacts included
(their email addresses are not).

## Fresh data

You don't need to do anything: before each run, if the loaded SimplifyJobs list is
older than today, the agent downloads today's list (about 2 MB, a couple of seconds)
and loads it. "Today" is the real date, so "since Monday" means this week. If the
download fails (no network), the run goes ahead on the list already loaded, with a note.

The same daily refresh also reads every active Greenhouse, Lever, and Ashby posting
(about 1,300, under a minute, no model calls, so free) and saves what each says about
sponsorship, citizenship, graduation year, and its deadline (`scan.py`). The job list
itself leaves sponsorship blank for almost every role, so this is where most
"won't sponsor" answers come from. Search then puts roles you can take first and,
since you need sponsorship, leaves out roles whose posting refuses it (unless you ask
about that company by name). Postings the board has taken down are left out too.
If a job board says "too many requests", the scan waits and tries again, then uses the
copy saved earlier.

To refresh by hand or check what is loaded:

```bash
uv run python refresh.py             # download, load, scan postings, rebuild the passage index
uv run python refresh.py --no-scan   # skip the posting scan
uv run python refresh.py --status    # which list is loaded
uv run python scan.py --status       # what the scanned postings say about sponsorship
```

The last 7 downloads are kept in `data/snapshots/`, and older ones are removed. The
2026-10-31 copy in git is never removed.

Full postings (Greenhouse, Lever, Ashby) are saved in `data/http_cache/` and fetched again once a saved copy is
over 24 hours old (`HTTP_CACHE_MAX_AGE_H` changes this). A posting that has been taken
down is reported as closed. If a site can't be reached, the agent uses the saved copy
and prints a note.

### Every morning at 8:00 (macOS)

Optional: a LaunchAgent can do the full refresh (download, scan, index) once a day, so
the first run of the day doesn't wait for it. Runs later that day see that the loaded
list is today's and don't refresh again. If the Mac is asleep at 8:00, it runs when the
Mac wakes; if it is off, that day's first run refreshes as usual. If the list download
times out, it is tried up to three more times.

```bash
scripts/daily_refresh.sh print       # show the filled-in plist, change nothing
scripts/daily_refresh.sh install     # write it to ~/Library/LaunchAgents and load it
scripts/daily_refresh.sh run         # run it now, to test it
scripts/daily_refresh.sh status      # is it loaded, and the end of data/refresh.log
scripts/daily_refresh.sh uninstall   # unload it and delete the plist
```

- Install again after moving this folder or `uv`: the plist holds both paths.
- macOS protects Downloads, Desktop, and Documents from background jobs. If this folder
  is in one of them, test with `run`, then `status`. If the exit code is not 0 or it says
  "Operation not permitted", move the folder elsewhere and install again.
- The log is `data/refresh.log`. If the job can't even start, the reason is in
  `~/Library/Logs/internship-agent-refresh.log`; `status` shows both.
- The scan is free; indexing new passages costs a little (see `usage.py --by-model`).
- To uninstall by hand:
  `launchctl bootout gui/$(id -u)/local.internship-agent.refresh`, then delete
  `~/Library/LaunchAgents/local.internship-agent.refresh.plist`.

## Running

```bash
uv run python run_agent.py "new SWE internships since Monday"
uv run python run_agent.py "quant internships in NYC that sponsor visas"
```

Each run prints a report and its cost, and saves `runs/<timestamp>.md` (readable) and
`runs/<timestamp>.json` (the result plus a trace of every model and tool call). `runs/`
is not committed.

- A date limit ("since Monday", "this week", "new") is applied only when the request
  names one; otherwise older roles that are still open are searched too.
- A general request ("software or AI internships in the US") searches each of your
  `target_roles` that fits it, merges the results, and returns 10 to 15 roles when that
  many fit. They are ordered by fewest failed checks, then sponsorship (pass, unknown,
  fail), then newest. A request about one company or keyword stays narrow and can return
  fewer.
- The agent opens up to 5 readable postings before answering, so their requirements,
  deadlines, and eligibility come from the posting.
- A run costs about $0.01 (measured 2026-12-21: $0.006 to $0.014).
- `--no-refresh` uses the list already loaded, without downloading.
- `AS_OF=2026-10-31` pretends today is another date (for example, with an old list).
- `--session NAME` keeps a conversation: later requests remember earlier ones.
- `--confirm` lets the agent add calendar events in this run. Without it, it never writes
  to the calendar.
- Drafted follow-up messages are only saved, never sent.
- `LLM_CACHE=0` skips saved model answers. `GEMINI_MODEL` picks another model (default
  `gemini-3.1-flash-lite`). `LLM_MIN_GAP=4.2` spaces out calls if you are on the free tier.

## Web page

A local page for the same runs: type a request, click Run, and see the ranked roles
as cards (apply link, deadline, the three checks with their evidence, fit reason,
requirements), plus the notes, outreach, tool calls, and cost. Past runs are listed on
the left and open with a click.

- **Applications:** each card has Save, Applied, Not interested, and Undo. *My
  applications* lists the roles you applied to and saved, with links and dates. Roles
  marked applied or not interested no longer appear in searches; saved ones do, marked
  as saved. A status covers every copy of a role (same company, title, and degrees), is
  kept in `data/agent.db`, and survives refreshes, even if the role leaves the list.
- **Closing soon:** open roles whose deadline is in the next 14 days: saved roles first,
  then others that fail none of your checks, soonest first. Roles marked applied or not
  interested are left out.

```bash
uv run python web.py                 # then open http://127.0.0.1:8000
uv run python web.py --port 8001     # another port
```

It listens only on 127.0.0.1 and refuses requests from other sites, runs one request
at a time, and uses the same profile, refresh, and budget check as `run_agent.py`.
Runs started there are saved in `runs/` like any other.

## Public board

A plain page listing the open roles with what each posting says about sponsorship,
citizenship, and permission to work, in the employer's own words. It uses no model and no
profile. To build it on this computer, without contacting AWS:

```bash
uv run python publish.py --dry-run                # download, scan, write site/board.json (about a minute)
uv run python publish.py --dry-run --reuse-scan   # rebuild it from the saved scan, a few seconds
python3 -m http.server 8100 --bind 127.0.0.1 --directory site   # then open http://127.0.0.1:8100
```

If far fewer postings than last time could be read, or far fewer have a label, the old
`site/board.json` is kept and the command says why. `--force` skips those two checks when
the drop is real.

### Put it on AWS

`infra/` describes everything on AWS in Terraform. Every day at 8:00 New York time a
schedule starts `publish.py` in a container on Fargate, a computer rented only while it
runs. The job reads yesterday's board from a private S3 bucket, checks the new one, and
uploads it. CloudFront shows the page and the board, and is the only thing that can read
the bucket. An email arrives if the job fails, or if nothing was published for 26 hours.

You need Docker, the [AWS CLI](https://aws.amazon.com/cli/), and Terraform 1.11 or newer.
Sign in with `aws login`; no access keys are needed.

**Once,** make a private bucket for Terraform's state (its record of what it made), and the
two settings files, which git ignores:

```bash
cd infra
STATE="internship-board-tfstate-$(openssl rand -hex 6)"
aws s3api create-bucket --bucket "$STATE" --region us-east-2 \
  --create-bucket-configuration LocationConstraint=us-east-2
aws s3api put-bucket-versioning --bucket "$STATE" --versioning-configuration Status=Enabled
echo "bucket = \"$STATE\"" > backend.hcl
cp terraform.tfvars.example terraform.tfvars   # then put your email address in it
```

**To deploy,** the first time and after any change:

```bash
scripts/deploy.sh          # shows the plan and waits for "yes"
scripts/deploy.sh run      # start one run now, wait for it, and show its result
```

The first deploy sends an email from AWS: click its link, or no alert will reach you. Until
the first run has published, the "nothing was published" alert goes off; that is expected.

**To check it:**

```bash
scripts/deploy.sh status                          # each run's time, counts, and result
aws logs tail /internship-board/job --since 1d    # everything the job printed
terraform -chdir=infra output -raw site_url       # the page's address
```

A run that prints `"result": "blocked"` read far fewer postings, or found far fewer labels,
than the day before, so the old board stays up. If you have looked and the drop is real:
`scripts/deploy.sh run --force`. To pause the daily run, put `schedule_enabled = false` in
`infra/terraform.tfvars` and deploy; the "nothing was published" email will follow.

**To count visitors:** `scripts/deploy.sh visits` shows visitors and visits by week and day,
postings opened, and which group's link was used. Give each group its own link, such as
`<address>/?from=penn` (small letters, digits, and hyphens). The log keeps the time and what
was counted, and never the IP address or browser. Open `<address>/?count=off` once in each
browser of your own, so your visits aren't counted. After the first setup, logs can take up
to 12 hours to start.

**To remove everything:** in the S3 console, choose *Empty* for the board's bucket and the
visits bucket (this deletes the daily history and the counts for good), then run `terraform -chdir=infra destroy`. Last, empty
and delete the state bucket named in `infra/backend.hcl`.

## Usage and cost

Every billed Gemini call is recorded in `data/usage.db` with its tokens and list-price
cost. Thinking tokens are counted, since Google bills them as output. Saved (cached)
answers cost nothing and are not counted.

```bash
uv run python usage.py               # today, last 7 days, this month, all time
uv run python usage.py --days 30     # one line per day
uv run python usage.py --by-model    # per model
```

Set `USAGE_MONTHLY_BUDGET=5` (USD) in `.env` to get a warning at 80% of it and to block
new runs once this month's spend reaches it. Prices are in `pricing.py`. The numbers are
estimates: Google's billing page is final. Embedding tokens are estimated at about 4
characters per token, because that API doesn't report them.

To look inside past runs: `uv run python trace_query.py runs` (see the file for more).

## Files

| File | Role |
|---|---|
| `run_agent.py` | Command-line runner: checks the budget, runs the agent, saves the report, prints the cost. `run_request()` does the same for other callers. |
| `web.py`, `web/index.html` | The local web page (standard library server, one HTML file). |
| `graph.py` | The agent: a model ⇄ tools loop capped at 25 steps, the prompt, feature switches, the extra searches and postings a run needs before its answer counts (`_next_call`), and `_finalize`, which checks the model's answer against tool data. |
| `tools.py` | `search_listings` (filters, merges duplicate listings), `get_job_detail` (full postings from Greenhouse, Lever, and Ashby), `search_documents`, `remember_fact`. Registers the outreach tools. |
| `outreach.py` | `research_company` (sourced claims), `suggest_contacts`, `draft_followup` (saves only, never sends), `add_event` (writes only with `--confirm`). |
| `constraints.py` | Sponsorship, class-year, and location checks in code: pass / fail / unknown, with evidence. |
| `grounding.py` | Keeps only the key requirements found in the posting text the model read; the rest are removed and listed in the report. |
| `scan.py` | Daily read of every readable posting: eligibility sentences, deadline, closed or not. Used to rank and check every listing. |
| `locations.py` | One matcher for cities, states, countries, and Remote. |
| `student_profile.py` | Checks a profile before a run. |
| `sources.py` | The SimplifyJobs list, and full postings from Greenhouse, Lever, and Ashby (`fetch_posting`), fetched through a disk cache that expires after a day (`data/http_cache/`). |
| `db.py` | Loads a saved list into the SQLite `listings` table (`data/agent.db`). |
| `applications.py` | Roles you saved, applied to, or are not interested in (the `applications` table of `data/agent.db`). |
| `deadlines.py` | Reads stored deadlines as dates (never guessed) and lists the roles closing soon. |
| `scripts/` | `daily_refresh.sh` and its plist template: the 8:00 refresh on macOS. `deploy.sh`: puts the public board on AWS, runs or checks its daily job, and counts visits (`visits.py`). |
| `refresh.py` | Downloads and loads today's list, runs the posting scan, rebuilds the passage index, removes old downloads. |
| `board.py` | The public board's rules: sponsorship labels with exact quotes, class-year sentences, category, place, and company name. Separate from `constraints.py`, which judges roles for one student. |
| `publish.py` | Builds the public board's data from the daily scan, checks it, and publishes it to S3, or writes `site/board.json` with `--dry-run`. |
| `Dockerfile`, `.dockerignore` | The image the daily job runs in on AWS, and the list of files allowed into it. |
| `infra/` | The public board's AWS setup in Terraform: the job (`job.tf`), the website (`website.tf`), the alerts (`alerts.tf`), and the visitor counts (`visits.tf`). |
| `site/` | The public board: `index.html` (one file, no framework), `count.txt` (requested to count a visit), and `board.json` (built, not committed). |
| `retrieval.py` | The passage index over postings and your projects (`data/index.db`). |
| `memory.py` | Long-term memory (dated facts, newest wins) and session summaries (`data/memory.db`). |
| `defenses.py` | Safety defenses: tool allowlist, untrusted-data fences, confirmation gate, contact-email hiding, output filter. Keep them on. |
| `llm.py` | Gemini client: retries, timeouts, an answer cache, token and latency usage per call. |
| `usage.py`, `pricing.py` | The spending ledger, the usage report, the monthly budget, and list prices. |
| `traces.py`, `trace_query.py` | Every model and tool call saved to `data/traces.db`, and a script to search it. |
| `tests/` | Unit tests for locations, class year and standing, the draft filter, memory, data freshness, the job board readers, requirement checking, search ranking and duplicates, searching several target roles, application statuses, deadlines, the 8:00 job, the web page, and the public board: `uv run python -m pytest -q`. |

## Known limits

- Full postings can be read from Greenhouse, Lever, and Ashby (about 1,300 of the
  5,150 active roles on 2026-12-19). Workday and company career sites have no public
  API, so those roles are judged from the listing alone and reported as failed sources.
- Only Greenhouse has a deadline field, and few postings fill it in (20 on 2026-12-21),
  so *Closing soon* is short. Other deadlines show as "none listed" even when the
  posting's text states one. Check the posting.
- Roles marked applied or not interested are hidden even when you ask about them by name.
  Press Undo first to search for one again. Telling the agent "I applied to X" in a
  request saves a memory, not a status: use the button.
- Key requirements are checked by word match, not meaning: a requirement reworded far from the posting's own words can be removed even though it's true. Removed ones are listed in the report.
- SimplifyJobs's list is for **Summer 2027**. For next season, the download link in
  `sources.py` and the default term in `tools.py` need changing.
- "No sponsorship" in a posting usually means no work visa (such as H-1B); a summer
  internship on F-1 CPT may still be possible. The agent treats any refusal as a fail
  and hides those roles, so ask about a company by name to see one anyway.
- Class standing like "junior or senior standing" is read as your standing in the
  current school year, so a sophomore fails it. Some employers mean the standing during
  the internship; check the posting if a role matters to you.
- A run returns at most 15 roles even when more fit. Mark the ones you have dealt with,
  or ask for one field or place, to see others.
- The agent can still repeat text planted in a posting in its notes.

## History

This started as a CIS 1990 final project (Dec 2026). The graded version, with its
evaluation, test cases, and results, is the git tag `final-submission`
(`git checkout final-submission` to see it). Data from the made-up student profiles used
there is in `data/archive/class-project/`.
