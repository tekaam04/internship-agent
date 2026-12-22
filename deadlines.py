"""
deadlines.py - read posting deadlines as dates, and list the roles closing soon.

    parse_deadline("2027-02-11T01:23:34-05:00")   # a datetime
    parse_deadline("rolling")                     # None: never guessed
    closing_soon(profile)                         # for the web page

scan.py stores a deadline exactly as the job board gives it. In practice only
Greenhouse has the field, always as a date and time with a UTC offset. A plain
date or a written date with a year ("January 15, 2027") is read too. Anything
else counts as no date, including numeric dates such as 1/2/2027, which mean
different days in different countries.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

import db

CLOSING_DAYS = 14
_WRITTEN = ("%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y")


def parse_deadline(text: str | None) -> date | datetime | None:
    """parse_deadline - a stored deadline as a date, or None if it is not clearly one.

    Parameters:
        text (str | None): The deadline as stored ("none listed" and other
            words are fine).

    Returns:
        date | datetime | None: A datetime when a time is given, else a date.
        The whole text must be the date: "Jan 5, 2027 or until filled" is None.
    """
    text = str(text or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None
    if re.match(r"\d{4}-\d{2}-\d{2}[T ]\d", text):
        try:
            return datetime.fromisoformat(re.sub(r"[zZ]$", "+00:00", text))
        except ValueError:
            return None
    for written in _WRITTEN:
        try:
            return datetime.strptime(" ".join(text.replace(",", " ").split()), written).date()
        except ValueError:
            continue
    return None


def _day(deadline: date | datetime) -> date:
    """_day - the calendar day of a deadline, as the posting states it."""
    return deadline.date() if isinstance(deadline, datetime) else deadline


def has_passed(deadline: date | datetime, now: datetime | None = None) -> bool:
    """has_passed - whether a deadline is over. A plain date lasts until the end of that day."""
    now = now or datetime.now(timezone.utc)
    if isinstance(deadline, datetime):
        return deadline.astimezone(timezone.utc) <= now.astimezone(timezone.utc)
    return deadline < now.astimezone().date()


def label(deadline: date | datetime) -> str:
    """label - a deadline for people, e.g. "Dec 28, 2026, 6:00 PM (UTC-05:00)"."""
    day = _day(deadline)
    text = f"{day:%b} {day.day}, {day.year}"
    if isinstance(deadline, datetime):
        text += f", {deadline.hour % 12 or 12}:{deadline:%M} {'AM' if deadline.hour < 12 else 'PM'}"
        if deadline.tzinfo:
            text += f" ({deadline.tzname()})"
    return text


def closing_soon(profile: dict, days: int = CLOSING_DAYS, now: datetime | None = None) -> list[dict]:
    """closing_soon - open roles whose deadline is in the next ``days`` days.

    Parameters:
        profile (dict): The student profile, for the checks.
        days (int): How far ahead to look.
        now (datetime | None): The current time; set only by tests.

    Returns:
        list[dict]: Saved roles first, then the others, each part soonest
        first. Each has the fields of a search result plus ``deadline`` (as
        stored), ``deadline_label``, ``days_left``, ``constraints`` (with
        evidence), and ``application`` (its status, or None).

    Description:
        Only active listings whose posting the last scan could read and found
        open are included. Roles marked applied or not interested are left
        out. A role you saved is always listed; any other must have no failed
        check ("unknown" is not a failure, as in search).
    """
    from applications import HIDDEN, statuses_for   # tools imports applications; avoid a cycle
    from constraints import check_constraints
    from scan import stored_postings
    from tools import listing_summary, merge_duplicates
    now = now or datetime.now(timezone.utc)
    today = now.astimezone().date()
    with db.connect() as conn:   # read-write, so the tables exist in an older database
        rows = conn.execute("SELECT l.* FROM listings l JOIN posting_facts f ON f.listing_id = l.id "
                            "WHERE l.active = 1 AND f.status = 'ok' AND f.deadline IS NOT NULL").fetchall()
    stored, marked = stored_postings([row["id"] for row in rows]), statuses_for(rows)
    roles = []
    for row in rows:
        facts, mark = stored[row["id"]], marked.get(row["id"])
        deadline = parse_deadline(facts["deadline"])
        if deadline is None or has_passed(deadline, now) or _day(deadline) > today + timedelta(days=days):
            continue
        if mark and mark["status"] in HIDDEN:
            continue
        checks = check_constraints(profile, row, facts["text"])
        if not mark and any(c["status"] == "fail" for c in checks.values()):
            continue
        moment = deadline if isinstance(deadline, datetime) else \
            datetime.combine(deadline, datetime.max.time())
        roles.append((mark is None, moment.timestamp(), row["company"], {
            **listing_summary(row), "_degrees": row["degrees"], "deadline": facts["deadline"],
            "deadline_label": label(deadline), "days_left": max(0, (_day(deadline) - today).days),
            "constraints": checks, "application": mark}))
    return merge_duplicates([role[-1] for role in sorted(roles, key=lambda r: r[:3])])
