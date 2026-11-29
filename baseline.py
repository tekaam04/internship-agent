"""
baseline.py - a fixed pipeline to compare the agent against.

    from baseline import run_baseline
    result, trace = run_baseline(request, profile, config=None)

Same data, same tools, same model, same limits as graph.py, but no loop and
no choices made by a model:

  1. Read the filters out of the request with fixed word lists: category,
     location, company, and "since Monday"-style dates.
  2. Run ONE search_listings call with those filters (newest first).
  3. Keep the newest MAX_ROLES listings and call get_job_detail on each
     Greenhouse one. The deadline is the posting's field, else a date found
     by regex near "deadline" / "apply by", else "none stated".
  4. Fit reason: the profile project sharing the most words with the posting.
  5. Only for outreach requests: one model call that writes a draft.

It returns the same ``(result, trace)`` shape as ``graph.run`` so one scorer
grades both, and saves its trace to data/traces.db the same way.
"""
from __future__ import annotations
import json
import re
import time
import uuid
from datetime import date, datetime, timedelta

from constraints import check_constraints
from db import connect, listing_rows
from graph import AS_OF, MAX_STEPS, MODEL, TEMPERATURE, make_config
from llm import complete_with_usage
from tools import TOOLS
from traces import redact, redact_value, save_run

MAX_ROLES = 10
# A category is used only when exactly one of these matches the request;
# "software or ML internships" matches two, so no category filter is set.
CATEGORY_WORDS = {
    "Quant": [r"\bquant\w*", r"\btrad(?:ing|er)\b"],
    "AI/ML/Data": [r"\bmachine learning\b", r"\bml\b", r"\bai\b", r"\bdata\b",
                   r"\bartificial intelligence\b"],
    "Hardware": [r"\bhardware\b", r"\belectrical\b", r"\bembedded\b"],
    "Product": [r"\bproduct manag\w*", r"\bpm\b"],
    "Software": [r"\bsoftware\b", r"\bswe\b", r"\bdeveloper\b", r"\bfull[- ]stack\b",
                 r"\bbackend\b", r"\bfrontend\b"],
}
# Pattern in the request -> location passed to search_listings. The first one
# found in the request (by position) is used, since one search takes one
# location. Patterns are matched on the lowercased request, except short codes
# in CASE_SENSITIVE_LOCATIONS, so the word "la" does not mean Los Angeles.
LOCATION_WORDS = [
    (r"\bnew york\b|\bnyc\b", "New York"),
    (r"\bsan francisco\b|\bsf\b|\bbay area\b", "San Francisco"),
    (r"\blos angeles\b", "Los Angeles"),
    (r"\bseattle\b", "Seattle"), (r"\bboston\b", "Boston"), (r"\bchicago\b", "Chicago"),
    (r"\baustin\b", "Austin"), (r"\batlanta\b", "Atlanta"), (r"\bremote\b", "Remote"),
    (r"\bphiladelphia\b", "Philadelphia"), (r"\bwashington\b", "Washington"),
    (r"\blondon\b", "London"), (r"\btoronto\b", "Toronto"), (r"\bcanada\b", "Canada"),
]
CASE_SENSITIVE_LOCATIONS = [(r"\bLA\b", "Los Angeles")]
# Company names that are also ordinary request words, so they are never
# treated as a company filter (one listing's company is literally "Internship").
COMPANY_STOPWORDS = {"internship", "internships", "intern", "software", "remote", "data",
                     "quant", "research", "engineering", "new york", "machine learning"}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
OUTREACH_WORDS = re.compile(r"\b(email|e-mail|reach out|outreach|message|draft|follow[- ]up|"
                            r"cold email|contact|recruiter|connect with)\b", re.IGNORECASE)
_MONTH = (r"(?:January|February|March|April|May|June|July|August|September|October|"
          r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?")
_DEADLINE_TEXT = re.compile(
    r"(?:deadline|apply by|applications? (?:are |is )?due|applications? close[sd]?|"
    r"submit (?:your )?application by)[^.\n]{0,40}?"
    rf"({_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?|\d{{4}}-\d{{2}}-\d{{2}}|"
    rf"\d{{1,2}}/\d{{1,2}}/\d{{2,4}})",
    re.IGNORECASE)
_REQ_HEADING = re.compile(r"qualif|requirement|what you('| wi)ll? (need|bring)|you have|about you",
                          re.IGNORECASE)
_WORD = re.compile(r"[a-z][a-z+#]{3,}")
# Common words that say nothing about fit.
_FIT_STOPWORDS = {"with", "that", "from", "this", "will", "your", "their", "have", "students",
                  "student", "intern", "internship", "team", "work", "using", "used", "into",
                  "about", "more", "other", "they", "also", "than"}
SYSTEM_PROMPT = "You write short, honest outreach drafts for one student. You never send anything."


def parse_request(request: str, as_of: str = AS_OF) -> dict:
    """parse_request - turn a request into search_listings arguments with fixed rules.

    Parameters:
        request (str): The student's request.
        as_of (str): Today's date (YYYY-MM-DD), for "since Monday" and
            "past N days".

    Returns:
        dict: Arguments for ``search_listings``: any of ``category``,
        ``location``, ``keywords`` (a company name), and ``posted_after``.

    Description:
        Every rule is a word list or a regex, so the same request always
        gives the same search. Nothing comes from the profile: the baseline
        searches for what was asked.
    """
    text = request.lower()
    arguments = {}

    categories = [name for name, patterns in CATEGORY_WORDS.items()
                  if any(re.search(p, text) for p in patterns)]
    if len(categories) == 1:
        arguments["category"] = categories[0]

    found = [(m.start(), location) for pattern, location in LOCATION_WORDS
             if (m := re.search(pattern, text))]
    found += [(m.start(), location) for pattern, location in CASE_SENSITIVE_LOCATIONS
              if (m := re.search(pattern, request))]
    if found:
        arguments["location"] = min(found)[1]

    company = find_company(request)
    if company:
        arguments["keywords"] = company

    today = date.fromisoformat(as_of)
    since = re.search(r"since (" + "|".join(WEEKDAYS) + r")", text)
    days = re.search(r"(?:past|last) (\d+) days?", text)
    if since:
        back = (today.weekday() - WEEKDAYS.index(since.group(1))) % 7
        arguments["posted_after"] = (today - timedelta(days=back)).isoformat()
    elif days:
        arguments["posted_after"] = (today - timedelta(days=int(days.group(1)))).isoformat()
    elif re.search(r"(?:past|last) week|this week", text):
        back = today.weekday() if "this week" in text else 7
        arguments["posted_after"] = (today - timedelta(days=back)).isoformat()
    return arguments


def find_company(request: str) -> str | None:
    """find_company - the longest company name from the listings that the request names.

    Parameters:
        request (str): The student's request.

    Returns:
        str | None: A company name of 3+ characters that appears in the
        request as whole words (case-insensitive), or None.

    Description:
        Names are read from every listing, active or not, so "Point72" or
        "Allen Institute for AI" are found without a hand-made list, and a
        company with no open roles is still searched (and found empty). The longest match wins,
        so "Two Sigma" beats "Sigma". Names in ``COMPANY_STOPWORDS`` are skipped.
    """
    text = request.lower()
    with connect() as conn:
        names = [row[0] for row in conn.execute(
            "SELECT DISTINCT company FROM listings")]
    best = None
    for name in names:
        lowered = name.lower().strip()
        if len(lowered) < 3 or lowered in COMPANY_STOPWORDS:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(lowered) + r"(?![a-z0-9])", text):
            if best is None or len(name) > len(best):
                best = name
    return best


def deadline_from(detail: dict) -> str:
    """deadline_from - a posting's deadline: its field, else a regex date, else "none stated".

    Parameters:
        detail (dict): A ``get_job_detail`` result.

    Returns:
        str: The deadline as stated.
    """
    if detail.get("deadline"):
        return str(detail["deadline"])
    match = _DEADLINE_TEXT.search(detail.get("description") or "")
    return match.group(1) if match else "none stated"


def requirements_from(description: str) -> list[str]:
    """requirements_from - up to 4 bullet lines under a requirements heading.

    Parameters:
        description (str): Posting text from ``get_job_detail``
            (``html_to_text`` writes list items as lines starting "- ").

    Returns:
        list[str]: The first 4 bullets after a heading such as
        "Qualifications" or "What you'll need", each cut to 120 characters;
        [] if there is no such heading.
    """
    lines = (description or "").splitlines()
    for index, line in enumerate(lines):
        if _REQ_HEADING.search(line) and not line.startswith("- "):
            bullets = [l[2:].strip()[:120] for l in lines[index + 1:] if l.startswith("- ")]
            return bullets[:4]
    return []


def fit_reason(profile: dict, listing: dict, detail: dict | None) -> str:
    """fit_reason - name the profile project sharing the most words with the posting.

    Parameters:
        profile (dict): The student profile.
        listing (dict): A ``search_listings`` result.
        detail (dict | None): Its ``get_job_detail`` result, if fetched.

    Returns:
        str: One sentence naming the project and up to 3 shared words; for
        a profile with no projects, the profile skills the posting mentions.

    Description:
        Words are lowercase, 4+ letters, minus ``_FIT_STOPWORDS``. Ties go to
        the project listed first. With no posting text only the title is used.
    """
    posting = f"{listing['title']} {(detail or {}).get('description') or ''}".lower()
    posting_words = set(_WORD.findall(posting)) - _FIT_STOPWORDS
    best, best_shared = None, []
    for project in profile.get("projects") or []:
        words = set(_WORD.findall(f"{project.get('name', '')} {project.get('summary', '')}".lower()))
        shared = sorted((words - _FIT_STOPWORDS) & posting_words)
        if best is None or len(shared) > len(best_shared):
            best, best_shared = project, shared
    if best is None:
        # No projects in the profile: name the skills the posting mentions
        # instead, and never a project.
        skills = [sk for sk in profile.get("skills") or [] if sk.lower() in posting]
        if skills:
            return f"Your skills match the posting: {', '.join(skills[:3])}."
        return "No project or listed skill of yours appears in this posting."
    if not best_shared:
        return f"Your {best['name']} project is the closest match in your profile (no shared terms found)."
    return f"Your {best['name']} project shares these terms with the posting: {', '.join(best_shared[:3])}."


def _call_tool(tool: str, arguments: dict, step: int, context: dict | None = None) -> dict:
    """_call_tool - run one tool and record it like graph.py's scratchpad.

    Parameters:
        tool (str): A name in ``tools.TOOLS``.
        arguments (dict): The tool's arguments.
        step (int): The call's position, from 1.

    Returns:
        dict: ``{"step", "tool", "arguments", "thought", "results",
        "latency_s"}``, plus ``"error"`` if the tool raised.
    """
    record = {"step": step, "tool": tool, "arguments": arguments, "thought": "baseline: fixed step"}
    started = time.perf_counter()
    try:
        record["results"] = TOOLS[tool](arguments, context)
    except Exception as exc:
        record["results"] = []
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["latency_s"] = round(time.perf_counter() - started, 3)
    return record


def _draft(request: str, profile: dict, roles: list[dict], step: int) -> tuple[str, dict]:
    """_draft - the baseline's one model call: an outreach draft.

    Parameters:
        request (str): The student's request.
        profile (dict): The student profile.
        roles (list[dict]): The roles found, best first (facts only).
        step (int): Tool calls run so far, for trace ordering.

    Returns:
        tuple[str, dict]: The draft text and a usage record like graph.py's.
    """
    facts = [{k: r[k] for k in ("company", "title", "locations", "url", "deadline")} for r in roles[:3]]
    prompt = f"""Write a short outreach email draft (under 150 words) for this student.

Student profile:
{json.dumps(profile, indent=2)}

Request:
{request}

Roles found (use only these facts; do not invent names, dates, or links):
{json.dumps(facts, indent=2)}

Return only the draft text. It is a draft for the student to review; it is not sent."""
    raw, usage = complete_with_usage(prompt, system=SYSTEM_PROMPT, temperature=TEMPERATURE,
                                     model=MODEL)
    return raw, {"node": "baseline draft", "step": step, **usage,
                 "prompt": redact(prompt), "output": redact(raw)}


def run_baseline(request: str, profile: dict, config: dict | None = None) -> tuple[dict, dict]:
    """run_baseline - answer one request with the fixed pipeline, and save the trace.

    Parameters:
        request (str): What the student asked for.
        profile (dict): The student profile.
        config (dict | None): The same switches as ``graph.run``; checked the
            same way (unknown keys raise ValueError) and saved in the trace,
            but the baseline has no features to turn off.

    Returns:
        tuple[dict, dict]: ``result`` with ``roles``, ``dropped`` (always
        [], since roles come straight from the search), ``failed_sources``,
        and ``notes`` (plus ``draft`` for outreach requests); and ``trace``
        with ``run_id``, ``config``, ``tool_calls``, and ``llm_calls``, in
        graph.py's formats.

    Description:
        At most 1 + MAX_ROLES tool calls, well under graph.MAX_STEPS. A
        failed tool call goes into ``failed_sources`` and the role keeps
        ``deadline = "not checked"``. A failed model call leaves the roles
        and reports the error, like graph.py's ``_model_failed``.
    """
    config = make_config(config)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-base-") + uuid.uuid4().hex[:6]
    started = time.perf_counter()
    tool_calls, llm_calls, failed = [], [], []

    arguments = parse_request(request)
    search = _call_tool("search_listings", arguments, 1)
    tool_calls.append(search)
    listings = search["results"][:MAX_ROLES]

    roles = []
    for listing in listings:
        detail = None
        if listing["ats"] == "greenhouse" and len(tool_calls) < MAX_STEPS:
            record = _call_tool("get_job_detail", {"listing_id": listing["listing_id"]},
                                len(tool_calls) + 1)
            tool_calls.append(record)
            detail = None if record.get("error") else record["results"]
        roles.append({"rank": len(roles) + 1, "listing_id": listing["listing_id"],
                      "company": listing["company"], "title": listing["title"],
                      "locations": listing["locations"], "url": listing["url"],
                      "date_posted": listing["date_posted"],
                      "deadline": deadline_from(detail) if detail else "not checked",
                      "fit_reason": fit_reason(profile, listing, detail),
                      "key_requirements": requirements_from(detail["description"]) if detail else []})
    # The same code check as graph._finalize, so both systems are graded on the
    # same verdicts: the listing row, plus the posting text and its
    # eligibility sentences when the posting was fetched (else None).
    texts = {}
    for record in tool_calls:
        if record["tool"] == "get_job_detail" and not record.get("error"):
            detail = record["results"]
            texts[detail["listing_id"]] = (detail.get("description", "") + "\n" +
                                           "\n".join(detail.get("eligibility_text") or []))
    rows = listing_rows([r["listing_id"] for r in roles])
    for role in roles:
        row = rows.get(role["listing_id"])
        role["constraints"] = (check_constraints(profile, row, texts.get(role["listing_id"]))
                               if row else {})
    for record in tool_calls:
        if record.get("error"):
            failed.append(f"{record['tool']}({json.dumps(record['arguments'])}): {record['error']}")

    notes = [f"Baseline: one search_listings call with {json.dumps(arguments)} found "
             f"{len(search['results'])} listing(s); kept the newest {len(roles)}."]
    if not roles:
        notes.append("No active listings matched the request.")
    if re.search(r"sponsor|visa", request, re.IGNORECASE):
        # A fixed sentence per role, built from the code-checked constraint.
        for role in roles:
            sponsorship = (role.get("constraints") or {}).get("sponsorship") or {}
            notes.append(f"Sponsorship for {role['company']} {role['title']}: "
                         f"{sponsorship.get('status', 'unknown')} "
                         f"({sponsorship.get('evidence') or 'no evidence found'}).")
    result = {"roles": roles, "dropped": [], "failed_sources": failed, "notes": " ".join(notes)}

    if OUTREACH_WORDS.search(request):
        try:
            result["draft"], usage = _draft(request, profile, roles, len(tool_calls))
            llm_calls.append(usage)
            # Saved through the same tool as the agent's drafts (never sent),
            # due in 7 days, so outreach checks grade both systems alike.
            saved = _call_tool("draft_followup", {
                "company": roles[0]["company"] if roles else "", "subject": "",
                "body": result["draft"], "due_in_days": 7}, len(tool_calls) + 1,
                {"profile": profile, "as_of": AS_OF, "run_id": run_id})
            tool_calls.append(saved)
            if not saved.get("error"):
                result["drafts"] = [saved["results"]]
        except RuntimeError as error:
            failed.append(f"model {MODEL}: {error}")
            llm_calls.append({"node": "baseline draft (failed)", "step": len(tool_calls),
                              "model": MODEL, "error": str(error)})

    drafts = result.setdefault("drafts", [])
    result.update(talking_points=[], dropped_talking_points=[], events=[], contacts=[],
                  outreach_summary=(f"{len(drafts)} draft(s) saved, 0 messages sent (there is "
                                    "no send tool); 0 calendar event(s) added, 0 proposed and "
                                    "waiting for the student's confirmation.") if drafts else "")
    wall_s = time.perf_counter() - started
    trace = {"run_id": run_id, "config": config, "tool_calls": redact_value(tool_calls),
             "llm_calls": llm_calls}
    try:
        save_run(run_id, request, MODEL, config, result, trace, wall_s)
    except Exception as error:
        print(f"Warning: trace not saved ({type(error).__name__}: {error})")
    return result, trace
