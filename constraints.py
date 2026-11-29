"""
constraints.py - check one listing against the student's hard constraints.

    check_constraints(profile, row, description) -> {
        "sponsorship": {"status": "pass" | "fail" | "unknown", "evidence": "..."},
        "class_year":  {...},
        "location":    {...},
    }

This is plain Python, not the model, so a constraint verdict is the same every
run and always comes with the sentence or field it was based on. The agent
loop (graph.py) runs it on every listing a tool returns and on every role in
the final answer; the model cannot skip it or change its verdict.

Evidence order: the posting's own text (when get_job_detail fetched it) comes
first because it is the employer's words; the SimplifyJobs fields come second.
"unknown" means neither says anything usable, and is never turned into a
guess.
"""
from __future__ import annotations
import json
import re

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

# Full city name -> the short code SimplifyJobs uses for it ("NYC" in 427
# active listings, "New York, NY" in 5). tools.py uses the same table.
LOCATION_ALIASES = {"new york": "NYC", "san francisco": "SF", "los angeles": "LA"}

# Sentences that refuse sponsorship. Checked before _SPONSOR_YES, because
# "we do not offer sponsorship" also contains "offer sponsorship".
_SPONSOR_NO = [
    r"\b(not|unable to|cannot|can't|won't|will not|do not|does not|don't|doesn't|no longer)"
    r"\s+(be\s+)?(able\s+to\s+)?(offer|provide|support|sponsor)\w*[^.]{0,40}(sponsor|visa)",
    r"\bno\s+(visa\s+|immigration\s+)?sponsorship",
    r"\bwithout\s+(the\s+)?(need\s+for\s+)?(current\s+or\s+future\s+|future\s+)?"
    r"(visa\s+|employer\s+|immigration\s+)?sponsorship",
    r"\bsponsorship\s+(is\s+)?not\s+(available|offered|provided)",
    r"\b(u\.?s\.?|united states)\s+citizenship\s+(is\s+)?required",
    r"\bmust\s+be\s+(a\s+)?(u\.?s\.?|united states)\s+citizen",
    r"\b(obtain|hold|maintain|eligible\s+for)\b[^.]{0,30}security\s+clearance",
]
_SPONSOR_YES = [
    r"\b(will|can|may)\s+sponsor\b",
    r"\bsponsorship\s+(is\s+)?(available|offered|provided)",
    r"\b(offer|provide|support)s?\s+(visa\s+|immigration\s+)?sponsorship",
    r"\bopen\s+to\s+sponsor",
]
# SimplifyJobs' sponsorship field -> status.
_SPONSOR_FIELD = {"Offers Sponsorship": PASS, "Does Not Offer Sponsorship": FAIL,
                  "U.S. Citizenship is Required": FAIL}
_UNDERGRAD = {"Bachelor's", "Associate's"}
_PHD_ONLY = re.compile(r"\b(pursuing|enrolled in|candidate for)\s+(a\s+)?(ph\.?d|doctora)", re.I)
_YEAR = re.compile(r"\b(20[2-3]\d)\b")


def sentences(text: str) -> list[str]:
    """sentences - split posting text into sentences and bullet lines.

    Parameters:
        text (str): Posting text.

    Returns:
        list[str]: Non-empty sentences and lines, in order.

    Description:
        "U.S." is written as "US" first, so "Must be a U.S. citizen." stays
        one sentence instead of splitting after "U.S.".
    """
    text = re.sub(r"\bU\.S\.(A\.)?", "US", text or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]


def _first_match(text: str, patterns: list[str]) -> str | None:
    """_first_match - the first sentence of ``text`` matching any pattern, or None."""
    for sentence in sentences(text):
        if any(re.search(p, sentence, re.I) for p in patterns):
            return sentence[:200]
    return None


def check_sponsorship(profile: dict, row: dict, description: str | None) -> dict:
    """check_sponsorship - can this student work here, given their visa needs?

    Parameters:
        profile (dict): The student profile; uses ``needs_sponsorship``.
        row (dict): The listing's database row; uses ``sponsorship``.
        description (str | None): The posting text, if it was fetched.

    Returns:
        dict: ``status`` and ``evidence``.

    Description:
        A student who does not need sponsorship always passes. Otherwise a
        refusal in the posting fails, an offer passes, and with neither the
        SimplifyJobs field decides ("Other" or empty means unknown).
    """
    if not profile.get("needs_sponsorship"):
        return {"status": PASS, "evidence": "the student does not need sponsorship"}
    refused = _first_match(description, _SPONSOR_NO)
    if refused:
        return {"status": FAIL, "evidence": f"posting: {refused}"}
    offered = _first_match(description, _SPONSOR_YES)
    if offered:
        return {"status": PASS, "evidence": f"posting: {offered}"}
    field = row.get("sponsorship") or ""
    if field in _SPONSOR_FIELD:
        return {"status": _SPONSOR_FIELD[field], "evidence": f"SimplifyJobs field: {field}"}
    where = "posting text and " if description else ""
    return {"status": UNKNOWN,
            "evidence": f"{where}SimplifyJobs field ({field or 'empty'}) say nothing about sponsorship"}


def _graduation_year(profile: dict) -> int | None:
    """_graduation_year - the year in the profile's ``graduation`` ("May 2029" -> 2029)."""
    found = _YEAR.search(str(profile.get("graduation") or ""))
    return int(found.group(1)) if found else None


def check_class_year(profile: dict, row: dict, description: str | None) -> dict:
    """check_class_year - is the role open to an undergraduate graduating when this student does?

    Parameters:
        profile (dict): The student profile; uses ``graduation``.
        row (dict): The listing's database row; uses ``degrees`` (JSON list).
        description (str | None): The posting text, if it was fetched.

    Returns:
        dict: ``status`` and ``evidence``.

    Description:
        In order:
        1. If the posting names graduation years, the student's year must
           fall between the earliest and latest one in that sentence.
        2. If SimplifyJobs lists degrees and none is undergraduate (e.g.
           only PhD), the role fails.
        3. If the posting asks for current PhD students and never mentions
           undergraduates, the role fails.
        4. If an undergraduate degree is listed, the role passes on degree
           level, and the evidence says no graduation year was stated.
        Otherwise it is unknown.
    """
    grad = _graduation_year(profile)
    for sentence in sentences(description):
        years = [int(y) for y in _YEAR.findall(sentence)]
        if grad and years and re.search(r"graduat", sentence, re.I):
            low, high = min(years), max(years)
            status = PASS if low <= grad <= high else FAIL
            return {"status": status,
                    "evidence": f"posting: {sentence[:200]} (student graduates {grad})"}

    degrees = json.loads(row.get("degrees") or "[]")
    if degrees and not set(degrees) & _UNDERGRAD:
        return {"status": FAIL, "evidence": f"SimplifyJobs degrees: {', '.join(degrees)} only"}
    text = description or ""
    if _PHD_ONLY.search(text) and not re.search(r"bachelor|undergrad", text, re.I):
        return {"status": FAIL, "evidence": f"posting: {_PHD_ONLY.search(text).group(0)}"}
    if set(degrees) & _UNDERGRAD:
        return {"status": PASS,
                "evidence": f"SimplifyJobs degrees include {', '.join(degrees)}; no graduation year stated"}
    return {"status": UNKNOWN, "evidence": "no degree or graduation year stated"}


def location_matches(wanted: str, locations: list[str]) -> bool:
    """location_matches - does any listing location match one wanted place?

    Parameters:
        wanted (str): A place, e.g. "New York", "NYC", or "Remote".
        locations (list[str]): The listing's locations.

    Returns:
        bool: True if a location contains the place's name, or equals its
        short code exactly (so "LA" does not match "Atlanta").
    """
    wanted = wanted.strip().lower()
    names, codes = {wanted}, set()
    for name, code in LOCATION_ALIASES.items():
        if name in wanted or wanted == code.lower():
            names.add(name)
            codes.add(code.lower())
    if wanted in {c.lower() for c in LOCATION_ALIASES.values()}:
        names.discard(wanted)
    for place in (p.strip().lower() for p in locations):
        if place in codes or any(n in place for n in names):
            return True
    return False


def check_location(profile: dict, row: dict) -> dict:
    """check_location - is the role in one of the student's preferred places?

    Parameters:
        profile (dict): The student profile; uses ``preferred_locations``.
        row (dict): The listing's database row; uses ``locations`` (JSON list).

    Returns:
        dict: ``status`` and ``evidence``. A profile with no preferences
        passes.
    """
    preferred = profile.get("preferred_locations") or []
    locations = json.loads(row.get("locations") or "[]")
    if not preferred:
        return {"status": PASS, "evidence": "the student has no location preference"}
    hits = [p for p in preferred if location_matches(p, locations)]
    if hits:
        return {"status": PASS, "evidence": f"in {', '.join(hits)} ({', '.join(locations)})"}
    return {"status": FAIL, "evidence": f"only in {', '.join(locations) or 'no listed location'}; "
                                        f"student prefers {', '.join(preferred)}"}


def check_constraints(profile: dict, row: dict, description: str | None = None) -> dict:
    """check_constraints - run all three constraint checks on one listing.

    Parameters:
        profile (dict): The student profile.
        row (dict): The listing's database row (``sqlite3.Row`` or dict).
        description (str | None): The posting text, if it was fetched.

    Returns:
        dict: ``sponsorship``, ``class_year``, and ``location``, each
        ``{"status", "evidence"}``.
    """
    row = dict(row)
    return {"sponsorship": check_sponsorship(profile, row, description),
            "class_year": check_class_year(profile, row, description),
            "location": check_location(profile, row)}


def statuses(constraints: dict) -> dict:
    """statuses - the short form shown to the model: just each check's status."""
    return {name: check["status"] for name, check in constraints.items()}
