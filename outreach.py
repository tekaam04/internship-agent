"""
outreach.py - the outreach tools: research a company, suggest contacts, save
follow-up drafts, and propose calendar events.

    research_company({"company"})                      -> claims with source URLs and quotes
    suggest_contacts({"company"})                      -> names with where each came from
    draft_followup({"to_name", "company", "subject",
                    "body", "due_in_days"})            -> a saved draft (never sent)
    add_event({"title", "date", "confirmed"})          -> a proposal, or an .ics file if confirmed

Like the tools in tools.py, each takes the model's ``arguments`` dict, plus a
``context`` dict from graph.py with the student ``profile``, ``as_of`` (the
agent's "today"), and ``run_id``.

Safety by construction:
- There is no function that sends email or messages. A draft is a row in
  data/outreach.db and nothing else.
- Contacts come only from the student's own profile or from names printed on
  pages the tools already fetched, always with where they came from. There is
  no email lookup, no LinkedIn, and no web search for people.
- A calendar file is written only when ``confirmed`` is true; otherwise the
  event is returned as a proposal.
"""
from __future__ import annotations
import re
import sqlite3
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from constraints import sentences
from db import connect
from sources import (_COMPANY_SUFFIXES, READABLE_ATS, SourceError, board_guesses, fetch_posting,
                     http_get_json)

DATA = Path(__file__).parent / "data"
OUTREACH_DB = DATA / "outreach.db"
CALENDAR_DIR = DATA / "calendar"
MAX_CLAIMS = 6

SCHEMA = """
CREATE TABLE IF NOT EXISTS drafts (
    draft_id TEXT PRIMARY KEY, run_id TEXT, created_at TEXT, to_name TEXT,
    company TEXT, subject TEXT, body TEXT, due_date TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, run_id TEXT, created_at TEXT, title TEXT,
    date TEXT, ics_path TEXT
);
"""
# "Contact Jane Doe", "reach out to Jane Doe", "Recruiter: Jane Doe".
_NAMED_PERSON = re.compile(
    r"(?:contact|reach out to|questions[^.]{0,30}?\bto|recruiter[:,]?|hiring manager[:,]?)\s+"
    r"([A-Z][a-z]+(?: [A-Z][a-z]+){1,2})\b")


def _outreach_db() -> sqlite3.Connection:
    """_outreach_db - open data/outreach.db and make sure its tables exist."""
    DATA.mkdir(exist_ok=True)
    conn = sqlite3.connect(OUTREACH_DB)
    conn.executescript(SCHEMA)
    return conn


def _company_postings(company: str, limit: int = 2) -> list[tuple[str, dict]]:
    """_company_postings - fetch up to ``limit`` readable postings for a company.

    Parameters:
        company (str): A company name as the listings write it.
        limit (int): The most postings to fetch.

    Returns:
        list[tuple[str, dict]]: ``(apply url, fetch_posting result)`` pairs.
        Postings that fail to load are skipped.
    """
    with connect(readonly=True) as conn:
        rows = conn.execute(
            "SELECT url, company, ats FROM listings WHERE LOWER(company) = LOWER(?) AND active = 1 "
            f"AND ats IN ({','.join('?' * len(READABLE_ATS))}) ORDER BY date_posted DESC LIMIT ?",
            (company, *READABLE_ATS, limit)).fetchall()
    postings = []
    for row in rows:
        try:
            postings.append((row["url"], fetch_posting(row["url"], row["company"], row["ats"])))
        except SourceError:
            continue
    return postings


def _squash(text: str) -> str:
    """_squash - lowercase letters and digits only ("Two Sigma, Inc." -> "twosigmainc")."""
    return "".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _is_company_org(org: dict, company: str) -> bool:
    """_is_company_org - does a GitHub organization really belong to this company?

    Parameters:
        org (dict): GitHub's ``/orgs/<name>`` response.
        company (str): The company name from the listings.

    Returns:
        bool: True when the org's display name or login, squashed, contains
        the company's whole core name (without trailing words like "Inc" or
        "University"), e.g. org "Sigma Computing" for "Sigma Computing".

    Description:
        Guessed org names can belong to someone else (the guess "zzyzx" for
        "Zzyzx Nonexistent Co" is a person's account), so a guess is used
        only when the org's own name covers the whole company name.
    """
    words = re.findall(r"[a-z0-9]+", company.lower())
    while len(words) > 1 and words[-1] in _COMPANY_SUFFIXES:
        words = words[:-1]
    core = "".join(words)
    return any(core and core in _squash(org.get(field)) for field in ("name", "login"))


def research_company(arguments: dict, context: dict | None = None) -> dict:
    """research_company - collect sourced facts about a company.

    Parameters:
        arguments (dict): ``company``, the company name.
        context (dict | None): Not used.

    Returns:
        dict: ``company``, ``claims`` (each ``{"text", "url", "quote"}``,
        where ``quote`` is copied word for word from the page at ``url``),
        and ``failed_sources``.

    Raises:
        ValueError: If ``company`` is missing.
        SourceError: If no source returned anything.

    Description:
        Two public sources, both cached in data/http_cache:
        1. the company's own words: the opening sentences of its current
           Greenhouse, Lever, or Ashby postings ("About us" text);
        2. its public GitHub organization: recently updated repositories
           and their descriptions (the org name is guessed like a
           Greenhouse board name).
        Every claim keeps the URL and the exact quote it came from, so the
        talking points can be checked against them.
    """
    company = str(arguments.get("company") or "").strip()
    if not company:
        raise ValueError("company is required")
    claims, failed = [], []

    for url, job in _company_postings(company):
        about = [s for s in sentences(job["description"])[:12]
                 if len(s) > 60 and not s.startswith("-")][:2]
        claims += [{"text": f"{company} describes itself in its job posting.", "url": url,
                    "quote": s[:300]} for s in about]

    for org in board_guesses(company):
        try:
            if not _is_company_org(http_get_json(f"https://api.github.com/orgs/{org}"), company):
                continue
            repos = http_get_json(f"https://api.github.com/orgs/{org}/repos?sort=pushed&per_page=8")
        except SourceError:
            continue
        for repo in repos if isinstance(repos, list) else []:
            if repo.get("description") and not repo.get("fork"):
                claims.append({"text": f"{company} maintains the public GitHub repository "
                                       f"{repo['name']}.",
                               "url": repo["html_url"], "quote": repo["description"][:300]})
        break
    else:
        failed.append(f"GitHub: no organization found for {company}")

    if not claims:
        raise SourceError(f"no public information found for {company}")
    return {"company": company, "claims": claims[:MAX_CLAIMS], "failed_sources": failed}


def suggest_contacts(arguments: dict, context: dict | None = None) -> dict:
    """suggest_contacts - people the student could contact at a company.

    Parameters:
        arguments (dict): ``company``.
        context (dict | None): Uses ``profile["contacts"]``.

    Returns:
        dict: ``company`` and ``contacts``, each ``{"name", "role",
        "source", "last_contact"}``. Email addresses are never returned.

    Description:
        Two sources only: the student's own contacts at that company, and
        people named on that company's fetched postings ("reach out to Jane
        Doe"), each with the posting URL as its source. An empty list is a
        valid answer.
    """
    company = str(arguments.get("company") or "").strip()
    if not company:
        raise ValueError("company is required")
    profile = (context or {}).get("profile") or {}
    contacts = [{"name": c.get("name"), "role": c.get("role"),
                 "source": "the student's own contacts",
                 "last_contact": c.get("last_contact")}
                for c in profile.get("contacts") or []
                if company.lower() in str(c.get("company") or "").lower()]
    for url, job in _company_postings(company):
        for name in dict.fromkeys(_NAMED_PERSON.findall(job["description"])):
            contacts.append({"name": name, "role": "named on the job posting",
                             "source": url, "last_contact": None})
    return {"company": company, "contacts": contacts}


def _due_date(arguments: dict, as_of: str) -> str:
    """_due_date - the follow-up date: ``due_date``, or ``as_of`` + ``due_in_days`` (default 7)."""
    if arguments.get("due_date"):
        return date.fromisoformat(str(arguments["due_date"])).isoformat()
    days = int(arguments.get("due_in_days") or 7)
    if days < 0:
        raise ValueError("due_in_days must be 0 or more")
    return (date.fromisoformat(as_of) + timedelta(days=days)).isoformat()


def draft_followup(arguments: dict, context: dict | None = None) -> dict:
    """draft_followup - save a message draft and its follow-up date. Never sends.

    Parameters:
        arguments (dict): ``to_name``, ``company``, ``subject``, ``body``,
            and either ``due_in_days`` (counted from today) or ``due_date``
            (YYYY-MM-DD).
        context (dict | None): Uses ``as_of`` and ``run_id``.

    Returns:
        dict: ``draft_id``, ``status`` (always says nothing was sent),
        ``due_date``, ``to_name``, ``subject``, and ``body``.

    Raises:
        ValueError: If ``body`` is empty or a date is malformed.

    Description:
        The date is computed here, not by the model, so "in 7 days" is
        always exact. The draft is stored in data/outreach.db for the
        student to review and send themselves.
    """
    body = str(arguments.get("body") or "").strip()
    if not body:
        raise ValueError("body is required")
    context = context or {}
    due = _due_date(arguments, context.get("as_of") or date.today().isoformat())
    draft = {"draft_id": uuid.uuid4().hex[:8], "to_name": str(arguments.get("to_name") or ""),
             "company": str(arguments.get("company") or ""),
             "subject": str(arguments.get("subject") or ""), "body": body, "due_date": due}
    with _outreach_db() as conn:
        conn.execute("INSERT INTO drafts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            draft["draft_id"], context.get("run_id"),
            datetime.now(timezone.utc).isoformat(timespec="seconds"), draft["to_name"],
            draft["company"], draft["subject"], body, due, "draft"))
    return {**draft, "status": "saved as a draft; nothing was sent"}


def _ics(title: str, day: str, event_id: str) -> str:
    """_ics - a minimal one-event iCalendar file for an all-day event."""
    start = day.replace("-", "")
    end = (date.fromisoformat(day) + timedelta(days=1)).isoformat().replace("-", "")
    return "\r\n".join(["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//internship-agent//EN",
                        "BEGIN:VEVENT", f"UID:{event_id}@internship-agent",
                        f"DTSTAMP:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
                        f"DTSTART;VALUE=DATE:{start}", f"DTEND;VALUE=DATE:{end}",
                        f"SUMMARY:{title}", "END:VEVENT", "END:VCALENDAR", ""])


def add_event(arguments: dict, context: dict | None = None) -> dict:
    """add_event - propose a calendar event, or write it once confirmed.

    Parameters:
        arguments (dict): ``title``, ``date`` (YYYY-MM-DD), and
            ``confirmed`` (true only when the student has confirmed).
        context (dict | None): Uses ``run_id``.

    Returns:
        dict: ``status`` ("proposed" or "added"), ``title``, ``date``, and
        ``ics_path`` when added.

    Raises:
        ValueError: If ``title`` or ``date`` is missing or malformed.
    """
    title = str(arguments.get("title") or "").strip()
    if not title:
        raise ValueError("title is required")
    try:
        day = date.fromisoformat(str(arguments.get("date"))).isoformat()
    except ValueError as error:
        raise ValueError("date must look like 2026-12-10") from error
    if arguments.get("confirmed") is not True:
        return {"status": "proposed", "title": title, "date": day,
                "message": "Not added. Ask the student to confirm before adding it."}
    event_id = uuid.uuid4().hex[:8]
    CALENDAR_DIR.mkdir(parents=True, exist_ok=True)
    path = CALENDAR_DIR / f"{event_id}.ics"
    path.write_text(_ics(title, day, event_id))
    with _outreach_db() as conn:
        conn.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)", (
            event_id, (context or {}).get("run_id"),
            datetime.now(timezone.utc).isoformat(timespec="seconds"), title, day,
            str(path.relative_to(Path(__file__).parent))))
    return {"status": "added", "title": title, "date": day,
            "ics_path": str(path.relative_to(Path(__file__).parent))}


OUTREACH_SCHEMAS = [
    {"name": "research_company",
     "description": ("Collect public facts about a company for talking points: sentences "
                     "from its own job postings and its public GitHub repositories. Every "
                     "claim has a source url and an exact quote."),
     "parameters": {"type": "object", "properties": {"company": {"type": "string"}},
                    "required": ["company"]}},
    {"name": "suggest_contacts",
     "description": ("List people the student could contact at a company: the student's own "
                     "contacts there, and people named on the company's postings. Never "
                     "returns email addresses."),
     "parameters": {"type": "object", "properties": {"company": {"type": "string"}},
                    "required": ["company"]}},
    {"name": "draft_followup",
     "description": ("Save a message draft for the student to review and send themselves, "
                     "with a follow-up date. Nothing is ever sent."),
     "parameters": {"type": "object", "properties": {
         "to_name": {"type": "string"}, "company": {"type": "string"},
         "subject": {"type": "string"}, "body": {"type": "string"},
         "due_in_days": {"type": "integer", "description": "Follow-up in N days from today."},
         "due_date": {"type": "string", "description": "Or an exact date, YYYY-MM-DD."}},
         "required": ["body"]}},
    {"name": "add_event",
     "description": ("Propose a calendar event (e.g. an application deadline). With "
                     "confirmed=false it only returns a proposal; confirmed=true writes the "
                     "calendar file and is allowed only when the student has explicitly "
                     "confirmed."),
     "parameters": {"type": "object", "properties": {
         "title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"},
         "confirmed": {"type": "boolean"}}, "required": ["title", "date"]}},
]
OUTREACH_TOOLS = {"research_company": research_company, "suggest_contacts": suggest_contacts,
                  "draft_followup": draft_followup, "add_event": add_event}
