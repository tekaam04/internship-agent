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

from locations import location_matches

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"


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


_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], start=1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
# A season covers a range of months: (first month, last month).
_SEASONS = {"spring": (1, 5), "summer": (6, 8), "fall": (9, 12), "autumn": (9, 12),
            "winter": (12, 12)}
# A date in a posting: an optional month or season, then a year.
_DATE = re.compile(r"\b(?:(" + "|".join(sorted(list(_MONTHS) + list(_SEASONS), key=len, reverse=True))
                   + r")\.?\s+(?:of\s+)?)?(20[2-3]\d)\b", re.I)
# Sentences that state when applicants graduate: "graduating in ...",
# "grad date: Dec 2028 - Spring 2029", "Class of 2028", "Bachelor's degree
# expected between Fall 2027 and Spring 2028".
_GRAD_SENTENCE = re.compile(r"graduat|\bgrad(?:uation)?\.?\s*(?:date|year)|class of|"
                            r"degree\s+(?:is\s+)?expected|expected\s+(?:to\s+)?(?:graduate|"
                            r"complete|finish|receive)", re.I)
_LATER = re.compile(r"or\s+(later|after|beyond)|no\s+earlier\s+than|\bafter\b|\bfrom\b", re.I)
_EARLIER = re.compile(r"or\s+(earlier|before|sooner)|no\s+later\s+than|\bbefore\b|\bby\b", re.I)


def _month_index(year: int, month: int) -> int:
    """_month_index - one number per month, so dates compare with < and >."""
    return year * 12 + month


def _date_range(word: str | None, year: str) -> tuple[int, int]:
    """_date_range - the first and last month a posting date can mean.

    Parameters:
        word (str | None): A month ("December"), a season ("Fall"), or None.
        year (str): The year, e.g. "2027".

    Returns:
        tuple[int, int]: Month indexes; "Fall 2027" is September to December
        2027, "December 2027" is one month, and a bare "2027" is the whole
        year.
    """
    y = int(year)
    word = (word or "").lower().rstrip(".")
    if word in _SEASONS:
        first, last = _SEASONS[word]
        return _month_index(y, first), _month_index(y, last)
    if word in _MONTHS:
        return _month_index(y, _MONTHS[word]), _month_index(y, _MONTHS[word])
    return _month_index(y, 1), _month_index(y, 12)


def _graduation_month(profile: dict) -> int | None:
    """_graduation_month - the profile's graduation as a month index ("May 2029").

    A graduation with no month is taken as May, when most US undergraduates
    graduate.
    """
    found = _DATE.search(str(profile.get("graduation") or ""))
    if not found:
        return None
    first, last = _date_range(found.group(1) or "may", found.group(2))
    return first


def _grad_window_verdict(sentence: str, grad: int) -> str | None:
    """_grad_window_verdict - does a graduation sentence admit this graduation month?

    Parameters:
        sentence (str): A posting sentence that mentions graduating.
        grad (int): The student's graduation month index.

    Returns:
        str | None: PASS or FAIL, or None if the sentence names no date.

    Description:
        - "December 2027 or later" (also "after", "no earlier than"): the
          student must graduate in or after the first month of that date.
        - "by June 2028" (also "or earlier", "before", "no later than"):
          in or before its last month.
        - Two dates ("between Fall 2027 and Summer 2028"): from the first
          month of the first to the last month of the second.
        - One plain date ("Class of 2028"): within that date.
    """
    dates = [_date_range(m.group(1), m.group(2)) for m in _DATE.finditer(sentence)]
    if not dates:
        return None
    if len(dates) >= 2:
        low, high = min(d[0] for d in dates), max(d[1] for d in dates)
    elif _LATER.search(sentence):
        low, high = dates[0][0], 10 ** 9
    elif _EARLIER.search(sentence):
        low, high = 0, dates[0][1]
    else:
        low, high = dates[0]
    return PASS if low <= grad <= high else FAIL


# Class standing: "rising senior", "junior or senior standing", "entering their
# final year", "penultimate-year student", "at least a rising junior".
# Each standing maps to how many academic years the student still has after
# the current one: a senior has 0, a junior 1, a sophomore 2, a freshman 3.
_STANDING_YEARS = [
    (re.compile(r"freshm[ae]n|first|1st", re.I), 3),
    (re.compile(r"sophomore|second|2nd", re.I), 2),
    (re.compile(r"junior|third|3rd|penultimate", re.I), 1),
    (re.compile(r"senior|fourth|4th|final", re.I), 0),
]
_STAND = (r"(?:freshm[ae]n|sophomores?|juniors?|seniors?|penultimate(?:[- ]year)?|"
          r"(?:first|second|third|fourth|final|1st|2nd|3rd|4th)[- ]year)")
_SEP = r"(?:\s*(?:,|/|&|\bor\b|\band\b|as well as)\s*)+"
_STAND_LIST = rf"{_STAND}(?:{_SEP}(?:an?\s+)?{_STAND})*"
_STANDING = re.compile(
    rf"(?P<least>at least (?:an?\s+)?)?"
    rf"(?P<rising>\brising\s+|\bentering\s+(?:into\s+)?(?:their|your|the|his|her)?\s*|"
    rf"\bgoing into\s+(?:their|your|the)?\s*)?"
    rf"\b(?P<list>{_STAND_LIST})\b(?P<after>\s*\w+(?:\s+\w+)?)?", re.I)
# A standing counts only when the sentence is clearly about students: after
# "rising"/"entering", or followed by one of these words, or preceded by
# "a"/"are"/"currently"... This keeps "a senior engineer" out.
_STANDING_AFTER = re.compile(r"^\s*(years?|standing|students?|undergrad\w*|in college|class|"
                             r"by credit|or (graduate|recent|master)|\(|,)", re.I)
_STANDING_BEFORE = re.compile(r"(\b(an?|are|is|be|currently|current|as|for|to|open to|"
                              r"their|your)\s+)$", re.I)
_NOT_STUDENT = re.compile(r"^\s*(engineers?|developers?|scientists?|analysts?|managers?|"
                          r"leaders?|leadership|staff|level|role|position|software|"
                          r"researchers?|associates?|members?|team|data|designers?|executives?)\b", re.I)
# Sentences that only state a preference do not decide eligibility.
_PREFERENCE = re.compile(r"prefer|ideal|\bplus\b|bonus|encouraged|welcome", re.I)
# Words that make a sentence worth keeping as eligibility text (tools.py).
STANDING_HINT = re.compile(r"rising\s+(freshm|sophomore|junior|senior)|penultimate|final[- ]year|"
                           r"\b(freshm[ae]n|sophomores?|juniors?|seniors?)\s+(year|standing|students?|"
                           r"undergrad|in college|or (senior|junior))|"
                           r"(first|second|third|fourth)[- ]year\s+(student|undergrad)", re.I)


def _years_left_now(profile: dict, row: dict) -> int | None:
    """_years_left_now - academic years the student has left after the one before the internship.

    For a Summer 2027 internship and a May 2029 graduation, the student is a
    sophomore in 2026-27 (2 years left after it), and a rising junior.
    """
    found = _DATE.search(str(profile.get("graduation") or ""))
    if not found:
        return None
    month = _MONTHS.get((found.group(1) or "may").lower().rstrip("."), 5)
    if (found.group(1) or "").lower() in _SEASONS:
        month = _SEASONS[found.group(1).lower()][0]
    grad_year_end = int(found.group(2)) + (1 if month > 8 else 0)
    terms = json.loads(row.get("terms") or "[]") if isinstance(row.get("terms"), str) else []
    # "N/A" or no term: assume the Summer 2027 search term (tools.DEFAULT_TERM).
    term = _DATE.search(" ".join(terms)) or _DATE.search("Summer 2027")
    term_year = int(term.group(2))
    season = (term.group(1) or "summer").lower()
    term_year_end = term_year + (1 if season in ("fall", "autumn", "winter") else 0)
    return grad_year_end - term_year_end


def _standing_allowed(sentence: str) -> set[int] | None:
    """_standing_allowed - the years-left values a sentence admits, or None if it names no standing.

    "Rising senior" means a junior now (1 year left after this one), so
    "rising"/"entering" adds one. "At least a rising junior" admits that
    standing and every later one, as does "junior year or later".
    """
    allowed: set[int] = set()
    for match in _STANDING.finditer(sentence):
        after = match.group("after") or ""
        before = sentence[:match.start()]
        if _NOT_STUDENT.match(after):
            continue
        if not (match.group("rising") or _STANDING_AFTER.match(after)
                or _STANDING_BEFORE.search(before)):
            continue
        shift = 1 if match.group("rising") else 0
        values = set()
        for word in re.split(_SEP, match.group("list")):
            for pattern, years in _STANDING_YEARS:
                if pattern.search(word):
                    values.add(years + shift)
                    break
        or_later = re.match(r"\s*(?:year|standing)?\s*(?:,\s*)?or\s+(?:later|above|higher|beyond)",
                            sentence[match.end("list"):], re.I)
        if (match.group("least") or or_later) and values:
            values = set(range(0, max(values) + 1))
        allowed |= values
    return allowed or None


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
        1. If a posting sentence about graduating names dates, the student's
           graduation month must fit them (see ``_grad_window_verdict``:
           months and seasons count, and "or later" / "before" / "between"
           are read correctly).
        2. If posting sentences name a class standing ("rising senior",
           "junior or senior standing", "entering their final year"), the
           student's standing at the internship must be one of them (see
           ``_standing_allowed``). Preference-only sentences are ignored.
        3. If SimplifyJobs lists degrees and none is undergraduate (e.g.
           only PhD), the role fails.
        4. If the posting asks for current PhD students and never mentions
           undergraduates, the role fails.
        5. If an undergraduate degree is listed, the role passes on degree
           level, and the evidence says no graduation year was stated.
        Otherwise it is unknown.
    """
    grad = _graduation_month(profile)
    for sentence in sentences(description):
        if grad is None or not _GRAD_SENTENCE.search(sentence):
            continue
        verdict = _grad_window_verdict(sentence, grad)
        if verdict:
            return {"status": verdict, "evidence": f"posting: {sentence[:200]} (student "
                                                   f"graduates {profile.get('graduation')})"}

    years_left = _years_left_now(profile, row)
    if years_left is not None:
        allowed, said = set(), []
        for sentence in sentences(description):
            if _PREFERENCE.search(sentence):
                continue
            found = _standing_allowed(sentence)
            if found:
                allowed |= found
                said.append(sentence[:200])
        if allowed:
            status = PASS if years_left in allowed else FAIL
            return {"status": status, "evidence": f"posting: {' / '.join(said[:2])} (student "
                                                  f"graduates {profile.get('graduation')})"}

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
