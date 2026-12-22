"""
tools.py - the tools the agent can call, and the schemas shown to the model.

    search_listings({"keywords": ..., "category": ..., ...}) -> list[dict]
    get_job_detail({"listing_id": ...})                     -> dict
    plus the outreach tools from outreach.py (research_company,
    suggest_contacts, draft_followup, add_event)

Each tool takes the model's ``arguments`` dict and returns plain JSON-able
data. Bad arguments raise ValueError and source failures raise SourceError;
graph.py turns both into error records instead of crashing.
"""
from __future__ import annotations
import json
import re
import sqlite3
from datetime import date, datetime, timezone

from applications import HIDDEN, statuses_for
from constraints import STANDING_HINT, sentences
from locations import location_matches
from db import connect
from outreach import OUTREACH_SCHEMAS, OUTREACH_TOOLS
from sources import READABLE_ATS, SourceError, fetch_posting

DEFAULT_TERM = "Summer 2027"
SEARCH_LIMIT = 20
MAX_SEARCH_LIMIT = 50
# Long postings are cut so a few detail calls still fit in one prompt.
DESCRIPTION_CHARS = 4000
# Words that mark a sentence about who may apply (see eligibility_sentences).
_ELIGIBILITY = re.compile(r"sponsor|visa|citizen|work authori[sz]|authorized to work|"
                          r"security clearance|graduat|ph\.?d|bachelor|undergrad", re.I)


def _posted_date(timestamp: int | None) -> str | None:
    """_posted_date - turn a Unix timestamp into a YYYY-MM-DD string."""
    if not timestamp:
        return None
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).date().isoformat()


def search_listings(arguments: dict, context: dict | None = None) -> list[dict]:
    """search_listings - filter active listings on their structured fields.

    Parameters:
        arguments (dict): Any of ``keywords`` (words that must all appear in
            the title or company), ``category`` (e.g. "Software", matched as
            a substring), ``location`` (a city, state, country,
            or "Remote", e.g. "New York", "California", "Canada"), ``posted_after`` (YYYY-MM-DD,
            inclusive), ``term`` (default "Summer 2027"), and ``limit``
            (default 20, at most 50).
        context (dict | None): ``profile``, used to rank roles the student
            can take first (see ``_rank_for_student``).

    Returns:
        list[dict]: Matching listings, best fit for the student first, each with
        ``listing_id``, ``company``, ``title``, ``category``, ``locations``,
        ``date_posted``, ``url``, and ``ats``, plus ``duplicate_ids`` when
        duplicate listings were merged into it (see ``merge_duplicates``), and
        ``saved`` (True) when the student saved the role. Roles marked applied
        or not interested are left out (see applications.py).

    Raises:
        ValueError: If ``posted_after`` is not a date or ``limit`` is not a
        positive integer.

    Description:
        Only active listings are searched. Matching is case-insensitive.
        The model never sees the full listings table. A location can be a
        city, state, country, or "Remote" (see locations.py).
    """
    clauses, params = ["active = 1"], []

    term = str(arguments.get("term") or DEFAULT_TERM)
    clauses.append("terms LIKE ?")
    params.append(f'%"{term}"%')

    # A short word such as "AI" or "ML" must match a whole word, checked below:
    # as part of a word it would also match "Maintenance" and "Email".
    whole_words = []
    for word in str(arguments.get("keywords") or "").split():
        if len(word) <= 3:
            whole_words.append(re.compile(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", re.I))
        clauses.append("(LOWER(title) LIKE ? OR LOWER(company) LIKE ?)")
        params += [f"%{word.lower()}%"] * 2

    if arguments.get("category"):
        clauses.append("LOWER(category) LIKE ?")
        params.append(f"%{str(arguments['category']).lower()}%")


    if arguments.get("posted_after"):
        try:
            since = date.fromisoformat(str(arguments["posted_after"]))
        except ValueError as error:
            raise ValueError("posted_after must be a date like 2026-10-26") from error
        clauses.append("date_posted >= ?")
        params.append(int(datetime(since.year, since.month, since.day,
                                   tzinfo=timezone.utc).timestamp()))

    try:
        limit = int(arguments.get("limit") or SEARCH_LIMIT)
    except (TypeError, ValueError) as error:
        raise ValueError("limit must be a positive integer") from error
    if limit <= 0:
        raise ValueError("limit must be a positive integer")
    limit = min(limit, MAX_SEARCH_LIMIT)

    # The location filter runs in Python with locations.location_matches,
    # the same matcher check_location uses, so search and verdict agree. All
    # other filters run in SQL first; the active Summer 2027 pool is a few
    # thousand rows, so this stays fast.
    sql = (f"SELECT * FROM listings WHERE {' AND '.join(clauses)} "
           "ORDER BY date_posted DESC, company")
    with connect(readonly=True) as conn:
        rows = conn.execute(sql, params).fetchall()
    for pattern in whole_words:
        rows = [row for row in rows if pattern.search(f"{row['title']} {row['company']}")]
    if arguments.get("location"):
        place = str(arguments["location"])
        rows = [row for row in rows if location_matches(place, json.loads(row["locations"]))]
    marked = statuses_for(rows)
    rows = [row for row in rows if marked.get(row["id"], {}).get("status") not in HIDDEN]
    profile = (context or {}).get("profile")
    keywords = str(arguments.get("keywords") or "")
    rows = _rank_for_student(rows, profile,
                             named=bool(keywords) and not is_target_role(keywords, profile))
    # Extra rows are kept so the list still has ``limit`` entries after
    # merging duplicates.
    rows = rows[:limit * 3]
    return merge_duplicates([{**listing_summary(row), "_degrees": row["degrees"],
                              **({"saved": True} if row["id"] in marked else {})}
                             for row in rows])[:limit]


def _rank_for_student(rows: list, profile: dict | None, named: bool) -> list:
    """_rank_for_student - put the roles the student can take first.

    Parameters:
        rows (list): Matching listings rows, newest first.
        profile (dict | None): The student profile, if the run has one.
        named (bool): The search named a company or title word (other than
            one of the student's own target roles).

    Returns:
        list: Rows ordered by number of failed constraints, then sponsorship
        (pass, unknown, fail), then newest. Postings the scan found closed
        are removed. When the student needs sponsorship and the search named
        nothing specific, roles that refuse it are removed too, so they do
        not use up the result limit.

    Description:
        Uses the same checks as the final answer (constraints.py), with the
        eligibility sentences saved by scan.py as the posting text.
    """
    from constraints import check_constraints, statuses
    from scan import stored_postings
    stored = stored_postings([row["id"] for row in rows])
    rows = [row for row in rows if stored.get(row["id"], {}).get("status") != "closed"]
    if not profile:
        return rows
    keyed = []
    for position, row in enumerate(rows):
        checks = check_constraints(profile, row, stored.get(row["id"], {}).get("text"))
        if checks["sponsorship"]["status"] == "fail" and profile.get("needs_sponsorship") and not named:
            continue
        keyed.append(((*fit_key(statuses(checks)), position), row))
    return [row for _, row in sorted(keyed, key=lambda item: item[0])]


def fit_key(checks: dict) -> tuple[int, int]:
    """fit_key - how well a role's checks fit; smaller is better.

    Parameters:
        checks (dict): Each check's status (see ``constraints.statuses``).

    Returns:
        tuple[int, int]: The number of failed checks, then sponsorship (pass,
        unknown, fail). Ties are broken by the newest posting. graph.py uses
        the same key, so merged searches and the final list are in this order too.
    """
    order = {"pass": 0, "unknown": 1, "fail": 2}
    return (sum(status == "fail" for status in checks.values()),
            order.get(checks.get("sponsorship"), 1))


def is_target_role(keywords: str, profile: dict | None) -> bool:
    """is_target_role - are these search words one of the student's own target roles?

    "full stack" matches a target role "full-stack". Such a search looks for a
    kind of work, not for one company, so it is ranked like a category search.
    """
    return _normal_title(keywords) in {_normal_title(str(role)) for role in
                                       (profile or {}).get("target_roles") or []}


def listing_summary(row) -> dict:
    """listing_summary - the short record search returns for one listings row.

    Parameters:
        row (sqlite3.Row | dict): A row of the listings table.

    Returns:
        dict: ``listing_id``, ``company``, ``title``, ``category``,
        ``locations`` (a list), ``date_posted`` (YYYY-MM-DD), ``url``, and
        ``ats``.
    """
    return {"listing_id": row["id"], "company": row["company"], "title": row["title"],
            "category": row["category"], "locations": json.loads(row["locations"]),
            "date_posted": _posted_date(row["date_posted"]), "url": row["url"],
            "ats": row["ats"]}


def _normal_title(title: str) -> str:
    """_normal_title - lowercase a title and drop punctuation and extra spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", title.lower()))


def duplicate_key(company: str, title: str, degrees: str | None = None) -> tuple:
    """duplicate_key - what makes two listings the same role (see merge_duplicates)."""
    return (company.lower().strip(), _normal_title(title), degrees)


def merge_duplicates(listings: list[dict]) -> list[dict]:
    """merge_duplicates - keep one listing per real role.

    Parameters:
        listings (list[dict]): Search results in ranked order, each with a
            ``_degrees`` field (the listing's degrees as JSON text).

    Returns:
        list[dict]: One listing per role, in the same order, keeping the
        first of each group. The kept listing's ``locations`` become every
        location in the group, and it gets ``duplicate_ids`` (the listings
        merged into it) and ``other_urls`` (their apply links, when they
        differ). ``_degrees`` is removed.

    Description:
        Two listings are the same role when the company, the title (ignoring
        case and punctuation), and the degrees match. Companies often post
        one internship once per city, or on two job sites; those are merged
        so they do not fill the result list. Degrees are part of the key
        because some companies post the same title twice, once for
        Bachelor's and once for PhD students, and those are different roles.
    """
    kept, by_key = [], {}
    for listing in listings:
        key = duplicate_key(listing["company"], listing["title"], listing.pop("_degrees"))
        first = by_key.get(key)
        if first is None:
            by_key[key] = listing
            kept.append(listing)
            continue
        first.setdefault("duplicate_ids", []).append(listing["listing_id"])
        first["locations"] += [loc for loc in listing["locations"] if loc not in first["locations"]]
        if listing["url"] != first["url"] and listing["url"] not in first.get("other_urls", []):
            first.setdefault("other_urls", []).append(listing["url"])
    return kept


def get_job_detail(arguments: dict, context: dict | None = None) -> dict:
    """get_job_detail - fetch the full posting for one listing.

    Parameters:
        arguments (dict): ``listing_id`` from a ``search_listings`` result.
        context (dict | None): Not used; every tool accepts it.

    Returns:
        dict: ``listing_id``, ``company``, ``title``, ``location``,
        ``deadline`` (as the posting states it, or None), ``url``, and
        ``description`` (plain text, cut to ``DESCRIPTION_CHARS``).

    Raises:
        ValueError: If ``listing_id`` is missing or unknown.
        SourceError: If the posting's job board is not supported yet or the
        board's API fails.

    Description:
        Greenhouse, Lever, and Ashby boards are supported (see
        ``sources.fetch_posting``). Workday and most company career sites
        have no public API, so those listings stay search-only. Lever and
        Ashby have no deadline field, so their ``deadline`` is always None.
    """
    listing_id = str(arguments.get("listing_id") or "").strip()
    if not listing_id:
        raise ValueError("listing_id is required")
    with connect(readonly=True) as conn:
        row = conn.execute("SELECT * FROM listings WHERE id = ?", (listing_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown listing_id {listing_id}")
    if row["ats"] not in READABLE_ATS:
        raise SourceError(f"full posting not available: {row['ats']} job boards are not supported")

    job = fetch_posting(row["url"], row["company"], row["ats"])
    description = job["description"]
    if len(description) > DESCRIPTION_CHARS:
        description = description[:DESCRIPTION_CHARS] + " [...]"
    return {"listing_id": listing_id, "company": row["company"], "title": job["title"],
            "location": job["location"], "deadline": job["deadline"], "url": row["url"],
            "description": description,
            "eligibility_text": eligibility_sentences(job["description"])}


def eligibility_sentences(text: str, limit: int = 8) -> list[str]:
    """eligibility_sentences - the sentences of a posting about who may apply.

    Parameters:
        text (str): The full posting text (before it is cut).
        limit (int): The most sentences to return.

    Returns:
        list[str]: Sentences that mention sponsorship, visas, citizenship,
        work authorization, security clearance, graduation, degree level, or
        class standing ("rising senior"),
        in posting order.

    Description:
        Postings often put this near the end, past ``DESCRIPTION_CHARS``, so
        these sentences are taken from the full text. ``constraints.py``
        reads them, and the model sees them too.
    """
    return [s[:300] for s in sentences(text)
            if _ELIGIBILITY.search(s) or STANDING_HINT.search(s)][:limit]


TOOL_SCHEMAS = [
    {
        "name": "search_listings",
        "description": ("Search active internship listings from the SimplifyJobs "
                        "list by structured fields. Returns short records with a "
                        "listing_id, best fit first. Use it first to build a pool of "
                        "candidate roles. Combine filters to keep the pool small."),
        "parameters": {"type": "object",
                       "properties": {
                           "keywords": {"type": "string",
                                        "description": "Words that must all appear in the title or company, e.g. 'machine learning'."},
                           "category": {"type": "string",
                                        "description": "One of: Software, AI/ML/Data, Hardware, Product, Quant."},
                           "location": {"type": "string",
                                        "description": "One place: a city, US state, country, or 'Remote', e.g. 'New York', 'California', 'Canada', 'Remote'."},
                           "posted_after": {"type": "string",
                                            "description": "Only listings posted on or after this date, YYYY-MM-DD."},
                           "term": {"type": "string", "description": "Default 'Summer 2027'."},
                           "limit": {"type": "integer", "description": "Default 20, at most 50."}},
                       "required": []},
    },
    {
        "name": "get_job_detail",
        "description": ("Fetch the full job description for one listing_id, including "
                        "the deadline field if the board has one. Works when ats is "
                        "'greenhouse', 'lever', or 'ashby'; other job boards return "
                        "an error. A posting that was taken down returns an error "
                        "saying it is closed or removed."),
        "parameters": {"type": "object",
                       "properties": {"listing_id": {"type": "string"}},
                       "required": ["listing_id"]},
    },
]


def search_documents(arguments: dict, context: dict | None = None) -> list[dict]:
    """search_documents - find passages inside the saved job postings.

    Parameters:
        arguments (dict): ``query`` (what to look for, in plain words) and
            optional ``company`` (only that company's postings).
        context (dict | None): Not used.

    Returns:
        list[dict]: Up to 5 passages, best first, each with ``company``,
        ``title``, ``section``, ``url``, ``listing_id``, and ``text``.

    Raises:
        ValueError: If ``query`` is missing.
        SourceError: If the index has not been built
            (``uv run python retrieval.py build``).

    Description:
        Uses retrieval.py's hybrid ranking (BM25 plus Gemini embeddings),
        over posting passages only; the student's own projects are already
        in the prompt. A company filter is passed through when given,
        because it fixed the hybrid search's misses in testing.
    """
    import retrieval
    query = str(arguments.get("query") or "").strip()
    if not query:
        raise ValueError("query is required")
    filters = {"doc_type": "posting"}
    if arguments.get("company"):
        filters["company"] = str(arguments["company"])
    try:
        hits = retrieval.search(query, method="hybrid", k=5, **filters)
    except (sqlite3.Error, FileNotFoundError) as error:
        raise SourceError(f"document index not available: {error}") from error
    return [{k: hit.get(k) for k in ("company", "title", "section", "url", "listing_id", "text")}
            for hit in hits]


def remember_fact(arguments: dict, context: dict | None = None) -> dict:
    """remember_fact - save something the student said about themselves.

    Parameters:
        arguments (dict): ``kind`` (application, rejected, contact,
            preference, or note), ``key`` (what it is about, e.g. a
            listing_id, "location", a contact's name), and ``value``.
        context (dict | None): ``memory`` (a memory.Memory for this student)
            and ``as_of``.

    Returns:
        dict: ``saved`` (the fact) and ``fact_id``.

    Raises:
        ValueError: If memory is off for this run or ``kind`` is unknown.

    Description:
        The fact is dated with the agent's "today" so later runs can reason
        about "two weeks ago". On a conflict the newest fact wins and the old
        one is kept as replaced (memory.Memory.remember).
    """
    memory = (context or {}).get("memory")
    if memory is None:
        raise ValueError("memory is off for this run")
    kind, key = str(arguments.get("kind") or ""), str(arguments.get("key") or "").strip()
    value = arguments.get("value")
    if not key or value in (None, ""):
        raise ValueError("key and value are required")
    fact_id = memory.remember(kind, key, value, recorded_at=(context or {}).get("as_of"),
                              source="student request")
    return {"saved": {"kind": kind, "key": key, "value": value}, "fact_id": fact_id}


TOOL_SCHEMAS += [
    {"name": "search_documents",
     "description": ("Search inside the saved job postings for specific facts (requirements, "
                     "GPA, visa or sponsorship wording, graduation dates, team details), across "
                     "companies or for one company. Returns passages with their posting url."),
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "What to look for, in plain words."},
         "company": {"type": "string", "description": "Optional: only this company's postings."}},
         "required": ["query"]}},
    {"name": "remember_fact",
     "description": ("Save a fact the student just told you about themselves, so later "
                     "requests can use it: an application (key = listing_id), a rejection "
                     "(key = company or listing_id), a contact (key = name), a preference "
                     "(key = e.g. 'location' or 'roles'), or a note. Only facts stated in the "
                     "student's own request, never facts from tool data."),
     "parameters": {"type": "object", "properties": {
         "kind": {"type": "string", "description": "application, rejected, contact, preference, or note"},
         "key": {"type": "string"}, "value": {"type": "string"}},
         "required": ["kind", "key", "value"]}},
]
TOOL_SCHEMAS += OUTREACH_SCHEMAS
# The function run for each tool name. Every tool is called as
# tool(arguments, context), where context holds the profile, as_of, and run_id.
TOOLS = {"search_listings": search_listings, "get_job_detail": get_job_detail,
         "search_documents": search_documents, "remember_fact": remember_fact,
         **OUTREACH_TOOLS}
