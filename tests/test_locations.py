"""
test_locations.py - table tests for locations.py, using real location strings
from the 2026-10-31 snapshot.

    uv run python -m pytest -q tests/test_locations.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from locations import location_matches, parse_location  # noqa: E402

# (wanted place, listing locations, should match)
CASES = [
    ("New York", ["NYC"], True),
    ("New York", ["New York, NY"], True),
    ("NYC", ["New York, NY"], True),
    ("New York", ["Albany, NY"], False),          # "New York" means the city
    ("New York State", ["Albany, NY"], False),     # unknown phrasing is not guessed
    ("LA", ["Atlanta, GA"], False),
    ("LA", ["LA"], True),
    ("Los Angeles", ["LA"], True),
    ("San Francisco", ["SF"], True),
    ("San Francisco", ["South SF"], False),
    ("California", ["San Jose, CA"], True),
    ("California", ["SF"], True),
    ("California", ["California"], True),
    ("CA", ["San Jose, CA"], True),
    ("California", ["Seattle, WA"], False),
    ("Washington", ["Seattle, WA"], True),         # the state
    ("Washington", ["Washington"], True),
    ("Washington", ["Washington, DC"], False),
    ("Washington DC", ["Washington, DC"], True),
    ("DC", ["Washington, DC"], True),
    ("Remote", ["Remote in USA"], True),
    ("Remote", ["Remote in UK"], False),
    ("Remote", ["Seattle, WA"], False),
    ("Canada", ["Toronto, ON, Canada"], True),
    ("Canada", ["Seattle, WA"], False),
    ("USA", ["Seattle, WA"], True),
    ("USA", ["Toronto, ON, Canada"], False),
    ("USA", ["United States"], True),
    ("Toronto", ["Toronto, ON, Canada"], True),
    ("Seattle", ["Seattle, WA"], True),
    ("Seattle, WA", ["Seattle, WA"], True),
    ("Arlington", ["Arlington County, Arlington, VA"], True),
    ("Boston", ["Boston, MA", "NYC"], True),
    ("Chicago", ["Chicago, IL"], True),
    ("Chicago", ["Chicagoland"], False),
    ("Amsterdam", ["Amsterdam, Netherlands"], True),
]


@pytest.mark.parametrize("wanted,locations,expected", CASES)
def test_location_matches(wanted, locations, expected):
    assert location_matches(wanted, locations) is expected


def test_parse_formats():
    assert parse_location("Toronto, ON, Canada") == {"city": "toronto", "state": "ON",
                                                     "country": "CA", "remote": False}
    assert parse_location("Remote in UK")["country"] == "UK"
    assert parse_location("Iowa") == {"city": None, "state": "IA", "country": "US", "remote": False}
