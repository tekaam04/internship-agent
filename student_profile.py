"""
student_profile.py - check a student profile before the agent uses it.

    from student_profile import load_profile
    profile, warnings = load_profile("profiles/my_profile.json")

The agent reads specific fields (see README, "Set up your profile"). A profile
with a missing or misspelled field would not crash the agent: the constraint
checks would quietly turn into "unknown". So the profile is checked first, and
a problem stops the run with a message naming the field.

Scope: the agent is built for US-based undergraduates (who may need visa
sponsorship) looking for Summer 2027 internships. A profile outside that scope
still runs, with a warning, because some checks (class year) assume an
undergraduate.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

from db import connect
from locations import parse_location, parse_place

UNDERGRAD_YEARS = range(2026, 2032)
UNDERGRAD_DEGREES = {"", "bachelor's", "bachelors", "bachelor", "ba", "bs", "bsc", "associate's",
                     "undergraduate"}


def known_cities() -> set[str]:
    """known_cities - every city name that appears in the listings table.

    Returns:
        set[str]: Lowercase city names, as ``locations.parse_location`` reads
        them, or an empty set if the database has not been built.
    """
    try:
        with connect(readonly=True) as conn:
            rows = conn.execute("SELECT DISTINCT locations FROM listings").fetchall()
    except Exception:
        return set()
    return {parse_location(loc)["city"] for (locs,) in rows for loc in json.loads(locs)
            if parse_location(loc)["city"]}


class ProfileError(ValueError):
    """A profile is missing a required field or has one in the wrong form."""


def profile_check(profile: dict) -> list[str]:
    """profile_check - validate a profile's fields.

    Parameters:
        profile (dict): A loaded profile.

    Returns:
        list[str]: Warnings, for things that work but may give weaker
        answers (no projects, a place the matcher reads as an unknown city,
        out-of-scope degree or graduation year).

    Raises:
        ProfileError: For a missing or malformed required field:
            ``graduation`` (text with a year, e.g. "May 2029"),
            ``needs_sponsorship`` (true or false), ``preferred_locations``
            (a list, may be empty), ``target_roles`` (a non-empty list), and
            ``projects`` (a list of {"name", "summary"}, may be empty).
    """
    if not isinstance(profile, dict):
        raise ProfileError("the profile must be a JSON object")
    problems, warnings = [], []

    year = re.search(r"\b(20\d\d)\b", str(profile.get("graduation") or ""))
    if not year:
        problems.append('graduation must contain a year, e.g. "May 2029"')
    elif int(year.group(1)) not in UNDERGRAD_YEARS:
        warnings.append(f"graduation year {year.group(1)} is outside the undergraduate years "
                        "this agent is built for")
    if not isinstance(profile.get("needs_sponsorship"), bool):
        problems.append("needs_sponsorship must be true or false")

    places = profile.get("preferred_locations")
    if not isinstance(places, list) or not all(isinstance(p, str) for p in places):
        problems.append('preferred_locations must be a list of places, e.g. ["New York", "Remote"]')
    else:
        cities = known_cities()
        for place in places:
            parsed = parse_place(place)
            if parsed["kind"] == "city" and parsed["value"] not in cities:
                warnings.append(f'"{place}" does not match any city in the listings; check the '
                                'spelling, or use a state or country (e.g. "California")')

    roles = profile.get("target_roles")
    if not isinstance(roles, list) or not roles:
        problems.append('target_roles must be a non-empty list, e.g. ["software engineering"]')

    projects = profile.get("projects")
    if not isinstance(projects, list) or not all(
            isinstance(p, dict) and p.get("name") and p.get("summary") for p in projects):
        problems.append('projects must be a list of {"name": ..., "summary": ...} (may be empty)')
    elif not projects:
        warnings.append("no projects: fit reasons can only use skills and target roles")

    for contact in profile.get("contacts") or []:
        if not isinstance(contact, dict) or not contact.get("name") or not contact.get("company"):
            problems.append('each contact needs at least "name" and "company"')
            break

    degree = str(profile.get("degree") or "").strip().lower()
    if degree not in UNDERGRAD_DEGREES:
        warnings.append(f'degree "{profile.get("degree")}" is outside this agent\'s scope '
                        "(undergraduates); class-year checks assume an undergraduate")

    if problems:
        raise ProfileError("profile problems: " + "; ".join(problems))
    return warnings


def load_profile(path: str | Path) -> tuple[dict, list[str]]:
    """load_profile - read a profile file and check it.

    Parameters:
        path (str | Path): A profile JSON file.

    Returns:
        tuple[dict, list[str]]: The profile and its warnings.

    Raises:
        ProfileError: If the file is not valid JSON or a required field is
        missing or malformed (the message names the file and the field).
    """
    try:
        profile = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ProfileError(f"{path}: cannot read the profile ({error})") from error
    try:
        return profile, profile_check(profile)
    except ProfileError as error:
        raise ProfileError(f"{path}: {error}") from error
