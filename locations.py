"""
locations.py - understand SimplifyJobs location strings and a student's places.

    parse_location("Toronto, ON, Canada") -> {"city": "toronto", "state": "ON", "country": "CA", "remote": False}
    parse_place("California")             -> {"kind": "state", "value": "CA"}
    location_matches("California", ["San Jose, CA"])  -> True

One matcher is used everywhere a place is compared: by search_listings (the
search tool) and by check_location (the constraint verdict), so the search and
the verdict can never disagree.

The formats were taken from an audit of the active Summer 2027 listings in the
2026-10-31 snapshot (554 distinct strings, 3,800 mentions):

    "City, ST"              2,674 mentions   "Seattle, WA"
    a bare state or country   515            "California", "United States"
    city codes                412            "NYC", "SF", "LA", "South SF"
    Canadian cities           136            "Toronto, ON, Canada"
    "City, Country"            38            "Amsterdam, Netherlands"
    remote                     25            "Remote in USA", "Remote in UK"

A listing with no country is in the US. Places are compared by meaning, not by
substring, so "LA" never matches "Atlanta" and "Washington" (the state) never
matches "Washington, DC".
"""
from __future__ import annotations
import re

US_STATES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "district of columbia": "DC",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID", "illinois": "IL",
    "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY", "louisiana": "LA",
    "maine": "ME", "maryland": "MD", "massachusetts": "MA", "michigan": "MI",
    "minnesota": "MN", "mississippi": "MS", "missouri": "MO", "montana": "MT",
    "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC", "north dakota": "ND",
    "ohio": "OH", "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA",
    "rhode island": "RI", "south carolina": "SC", "south dakota": "SD", "tennessee": "TN",
    "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}
STATE_CODES = set(US_STATES.values())
CANADA_PROVINCES = {"AB", "BC", "MB", "NB", "NL", "NS", "NT", "NU", "ON", "PE", "QC", "SK", "YT"}
# Country names (lowercase) -> a short country id.
COUNTRIES = {"usa": "US", "us": "US", "u.s.": "US", "united states": "US",
             "united states of america": "US", "america": "US",
             "canada": "CA", "uk": "UK", "united kingdom": "UK", "england": "UK",
             "netherlands": "NL", "france": "FR", "germany": "DE", "switzerland": "CH",
             "denmark": "DK", "hungary": "HU", "poland": "PL", "ireland": "IE", "india": "IN",
             "singapore": "SG", "israel": "IL", "japan": "JP", "spain": "ES", "australia": "AU",
             "united arab emirates": "AE", "uae": "AE"}
# SimplifyJobs city codes -> (city, state).
CITY_CODES = {"NYC": ("new york", "NY"), "SF": ("san francisco", "CA"),
              "LA": ("los angeles", "CA"), "SOUTH SF": ("south san francisco", "CA")}
# Ways a student may name a city -> the city's name in the listings.
CITY_ALIASES = {"nyc": "new york", "new york city": "new york", "manhattan": "new york",
                "sf": "san francisco", "la": "los angeles", "dc": "washington",
                "washington dc": "washington", "washington, dc": "washington",
                "washington d.c.": "washington", "philly": "philadelphia"}
# Cities a student is likely to mean when the name is also a state.
CITY_FIRST = {"new york": ("new york", "NY")}


def parse_location(text: str) -> dict:
    """parse_location - read one SimplifyJobs location string.

    Parameters:
        text (str): e.g. "Seattle, WA", "NYC", "Toronto, ON, Canada",
            "Remote in USA", "California", or "Amsterdam, Netherlands".

    Returns:
        dict: ``city`` (lowercase or None), ``state`` (US state or Canadian
        province code, or None), ``country`` (e.g. "US", "CA", "UK", or None
        if unknown), and ``remote`` (bool).
    """
    raw = text.strip().replace(" - ", ", ")      # "Dubai - United Arab Emirates"
    place = {"city": None, "state": None, "country": None, "remote": False}
    remote = re.fullmatch(r"remote(?:\s+in\s+(.+))?", raw, re.I)
    if remote:
        country = (remote.group(1) or "usa").strip().lower()
        return {**place, "remote": True, "country": COUNTRIES.get(country, country.upper())}
    if raw.upper() in CITY_CODES:
        city, state = CITY_CODES[raw.upper()]
        return {**place, "city": city, "state": state, "country": "US"}

    parts = [p.strip() for p in raw.split(",") if p.strip()]
    last = parts[-1]
    if len(parts) == 1:
        if last.lower() in US_STATES:
            return {**place, "state": US_STATES[last.lower()], "country": "US"}
        if last.lower() in COUNTRIES:
            return {**place, "country": COUNTRIES[last.lower()]}
        return {**place, "city": last.lower(), "country": "US"}
    if last.upper() in STATE_CODES:              # "City, ST" or "Area, City, ST"
        return {**place, "city": parts[-2].lower(), "state": last.upper(), "country": "US"}
    if last.lower() in COUNTRIES:                # "City, ON, Canada" or "City, Country"
        state = parts[-2].upper() if len(parts) >= 3 and parts[-2].upper() in CANADA_PROVINCES \
            else None
        return {**place, "city": parts[0].lower(), "state": state,
                "country": COUNTRIES[last.lower()]}
    return {**place, "city": parts[0].lower(), "country": None}


def parse_place(wanted: str) -> dict:
    """parse_place - understand one place a student or the model asked for.

    Parameters:
        wanted (str): e.g. "New York", "NYC", "California", "CA", "Canada",
            "Remote", "Seattle", "Seattle, WA", or "Washington DC".

    Returns:
        dict: ``kind`` ("remote", "country", "state", or "city") with
        ``value``; a city also has ``state`` (or None) and a remote place
        has ``country``.

    Description:
        A name that is both a city and a state is read as the city when
        students usually mean the city ("New York" -> New York City), and as
        the state otherwise ("Washington" -> WA; "Washington DC" is a city).
    """
    text = wanted.strip()
    low = text.lower().rstrip(".")
    remote = re.fullmatch(r"remote(?:\s+(?:in\s+)?(.+))?", low)
    if remote:
        country = (remote.group(1) or "usa").strip()
        return {"kind": "remote", "country": COUNTRIES.get(country, country.upper())}
    if low in CITY_ALIASES:
        city = CITY_ALIASES[low]
        state = "DC" if city == "washington" else CITY_FIRST.get(city, (city, None))[1]
        if city in ("san francisco", "los angeles"):
            state = "CA"
        return {"kind": "city", "value": city, "state": state}
    if low in CITY_FIRST:
        city, state = CITY_FIRST[low]
        return {"kind": "city", "value": city, "state": state}
    if low in COUNTRIES:
        return {"kind": "country", "value": COUNTRIES[low]}
    if low in US_STATES:
        return {"kind": "state", "value": US_STATES[low]}
    if text.upper() in STATE_CODES and len(text) == 2:
        return {"kind": "state", "value": text.upper()}
    if text.upper() in CANADA_PROVINCES and len(text) == 2:
        return {"kind": "state", "value": text.upper()}
    parsed = parse_location(text)
    return {"kind": "city", "value": parsed["city"] or low, "state": parsed["state"]}


def place_matches(wanted: dict, location: dict) -> bool:
    """place_matches - does one parsed listing location satisfy one parsed place?

    Parameters:
        wanted (dict): From ``parse_place``.
        location (dict): From ``parse_location``.

    Returns:
        bool: Remote matches remote roles in the same country; a country
        matches any location in it (remote included); a state matches any
        city in it and the bare state; a city matches the same city (and, if
        both name a state, the same state).
    """
    kind = wanted["kind"]
    if kind == "remote":
        return location["remote"] and location["country"] == wanted["country"]
    if kind == "country":
        return location["country"] == wanted["value"]
    if location["remote"]:
        return False
    if kind == "state":
        return location["state"] == wanted["value"]
    if location["city"] != wanted["value"]:
        return False
    return not (wanted.get("state") and location["state"]) or wanted["state"] == location["state"]


def location_matches(wanted: str, locations: list[str]) -> bool:
    """location_matches - is any of a listing's locations in the wanted place?

    Parameters:
        wanted (str): A place, e.g. "New York", "California", or "Remote".
        locations (list[str]): The listing's location strings.

    Returns:
        bool: True if at least one location matches (see ``place_matches``).
    """
    target = parse_place(wanted)
    return any(place_matches(target, parse_location(loc)) for loc in locations)
