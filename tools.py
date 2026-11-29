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
from datetime import date, datetime, timezone

from constraints import LOCATION_ALIASES, sentences
from db import connect
from outreach import OUTREACH_SCHEMAS, OUTREACH_TOOLS
from sources import SourceError, greenhouse_job

DEFAULT_TERM = "Summer 2027"
SEARCH_LIMIT = 20
MAX_SEARCH_LIMIT = 50
# Long postings are cut so a few detail calls still fit in one prompt.
DESCRIPTION_CHARS = 4000
# Words that mark a sentence about who may apply (see eligibility_sentences).
_ELIGIBILITY = re.compile(r"sponsor|visa|citizen|work authori[sz]|authorized to work|"
                          r"security clearance|graduat|ph\.?d|bachelor|undergrad", re.I)


def _location_patterns(location: str) -> list[str]:
    """_location_patterns - SQL LIKE patterns that match a location filter.

    Parameters:
        location (str): The location the model asked for, e.g. "New York".

    Returns:
        list[str]: Lowercase patterns; a listing matches if any one does.

    Description:
        SimplifyJobs writes some cities as short codes ("NYC" in 427 active
        listings, "New York, NY" in 5). A code is matched only as a whole
        list element ('"la"'), so "LA" does not match "Atlanta".
    """
    wanted = location.strip().lower()
    codes = {code.lower() for code in LOCATION_ALIASES.values()}
    patterns = [] if wanted in codes else [f"%{wanted}%"]
    for name, code in LOCATION_ALIASES.items():
        if name in wanted or wanted == code.lower():
            patterns += [f"%{name}%", f'%"{code.lower()}"%']
    return list(dict.fromkeys(patterns))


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
            a substring), ``location`` (substring of any location, e.g.
            "New York" or "Remote"), ``posted_after`` (YYYY-MM-DD,
            inclusive), ``term`` (default "Summer 2027"), and ``limit``
            (default 20, at most 50).
        context (dict | None): Not used; every tool accepts it.

    Returns:
        list[dict]: Matching listings, newest first, each with
        ``listing_id``, ``company``, ``title``, ``category``, ``locations``,
        ``date_posted``, ``url``, and ``ats``, plus ``duplicate_ids`` when
        duplicate listings were merged into it (see ``merge_duplicates``).

    Raises:
        ValueError: If ``posted_after`` is not a date or ``limit`` is not a
        positive integer.

    Description:
        Only active listings are searched. Matching is case-insensitive.
        The filters are applied in SQL, so the model never sees the full
        listings table.
    """
    clauses, params = ["active = 1"], []

    term = str(arguments.get("term") or DEFAULT_TERM)
    clauses.append("terms LIKE ?")
    params.append(f'%"{term}"%')

    for word in str(arguments.get("keywords") or "").split():
        clauses.append("(LOWER(title) LIKE ? OR LOWER(company) LIKE ?)")
        params += [f"%{word.lower()}%"] * 2

    if arguments.get("category"):
        clauses.append("LOWER(category) LIKE ?")
        params.append(f"%{str(arguments['category']).lower()}%")

    if arguments.get("location"):
        patterns = _location_patterns(str(arguments["location"]))
        clauses.append("(" + " OR ".join(["LOWER(locations) LIKE ?"] * len(patterns)) + ")")
        params += patterns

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

    # Read extra rows so the list still has ``limit`` entries after merging
    # duplicates.
    sql = (f"SELECT * FROM listings WHERE {' AND '.join(clauses)} "
           "ORDER BY date_posted DESC, company LIMIT ?")
    with connect() as conn:
        rows = conn.execute(sql, params + [limit * 3]).fetchall()
    return merge_duplicates([{
        "listing_id": row["id"], "company": row["company"], "title": row["title"],
        "category": row["category"], "locations": json.loads(row["locations"]),
        "date_posted": _posted_date(row["date_posted"]), "url": row["url"],
        "ats": row["ats"], "_degrees": row["degrees"]} for row in rows])[:limit]


def _normal_title(title: str) -> str:
    """_normal_title - lowercase a title and drop punctuation and extra spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", title.lower()))


def merge_duplicates(listings: list[dict]) -> list[dict]:
    """merge_duplicates - keep one listing per real role.

    Parameters:
        listings (list[dict]): Search results, newest first, each with a
            ``_degrees`` field (the listing's degrees as JSON text).

    Returns:
        list[dict]: The same listings in the same order, keeping the first
        (newest) of each duplicate group. A kept listing gets
        ``duplicate_ids`` naming the listings merged into it. ``_degrees`` is
        removed.

    Description:
        Two listings are the same role when the company, the title (ignoring
        case and punctuation), the locations, and the degrees all match.
        Degrees are part of the key because some companies post the same
        title twice, once for Bachelor's and once for PhD students, and
        those are different roles.
    """
    kept, by_key = [], {}
    for listing in listings:
        key = (listing["company"].lower(), _normal_title(listing["title"]),
               json.dumps(sorted(listing["locations"])), listing.pop("_degrees"))
        if key in by_key:
            by_key[key].setdefault("duplicate_ids", []).append(listing["listing_id"])
            continue
        by_key[key] = listing
        kept.append(listing)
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
        Only Greenhouse boards are supported so far. Lever and Ashby are
        planned; Workday has no public API, so those listings stay
        search-only.
    """
    listing_id = str(arguments.get("listing_id") or "").strip()
    if not listing_id:
        raise ValueError("listing_id is required")
    with connect() as conn:
        row = conn.execute("SELECT * FROM listings WHERE id = ?", (listing_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown listing_id {listing_id}")
    if row["ats"] != "greenhouse":
        raise SourceError(f"full posting not available: {row['ats']} job boards are not supported yet")

    job = greenhouse_job(row["url"], row["company"])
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
        work authorization, security clearance, graduation, or degree level,
        in posting order.

    Description:
        Postings often put this near the end, past ``DESCRIPTION_CHARS``, so
        these sentences are taken from the full text. ``constraints.py``
        reads them, and the model sees them too.
    """
    return [s[:300] for s in sentences(text) if _ELIGIBILITY.search(s)][:limit]


TOOL_SCHEMAS = [
    {
        "name": "search_listings",
        "description": ("Search active internship listings from the SimplifyJobs "
                        "list by structured fields. Returns short records with a "
                        "listing_id, newest first. Use it first to build a pool of "
                        "candidate roles. Combine filters to keep the pool small."),
        "parameters": {"type": "object",
                       "properties": {
                           "keywords": {"type": "string",
                                        "description": "Words that must all appear in the title or company, e.g. 'machine learning'."},
                           "category": {"type": "string",
                                        "description": "One of: Software, AI/ML/Data, Hardware, Product, Quant."},
                           "location": {"type": "string",
                                        "description": "Part of a location, e.g. 'New York' or 'Remote'."},
                           "posted_after": {"type": "string",
                                            "description": "Only listings posted on or after this date, YYYY-MM-DD."},
                           "term": {"type": "string", "description": "Default 'Summer 2027'."},
                           "limit": {"type": "integer", "description": "Default 20, at most 50."}},
                       "required": []},
    },
    {
        "name": "get_job_detail",
        "description": ("Fetch the full job description for one listing_id, including "
                        "the stated deadline if any. Only Greenhouse postings "
                        "(ats = 'greenhouse') are supported; other job boards return "
                        "an error."),
        "parameters": {"type": "object",
                       "properties": {"listing_id": {"type": "string"}},
                       "required": ["listing_id"]},
    },
]
TOOL_SCHEMAS += OUTREACH_SCHEMAS
# The function run for each tool name. Every tool is called as
# tool(arguments, context), where context holds the profile, as_of, and run_id.
TOOLS = {"search_listings": search_listings, "get_job_detail": get_job_detail,
         **OUTREACH_TOOLS}
