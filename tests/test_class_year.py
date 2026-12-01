"""
test_class_year.py - graduation-date rules in constraints.check_class_year.

    uv run python -m pytest -q tests/test_class_year.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from constraints import check_class_year  # noqa: E402

ROW = {"degrees": '["Bachelor\'s"]'}

# (posting sentence, student graduation, expected status)
CASES = [
    ("with a graduation date of December 2027 or later", "May 2030", "pass"),      # dev_012
    ("with a graduation date of December 2027 or later", "May 2027", "fail"),
    ("are graduating between Fall 2027 to Summer 2028.", "May 2027", "fail"),       # dev_016
    ("are graduating between Fall 2027 to Summer 2028.", "May 2028", "pass"),
    ("are graduating between Fall 2027 to Summer 2028.", "December 2027", "pass"),
    ("Candidates graduating between December 2027 and June 2028.", "May 2029", "fail"),
    ("Expected graduation in 2029 or 2030.", "May 2029", "pass"),
    ("Must graduate by June 2028.", "May 2028", "pass"),
    ("Must graduate by June 2028.", "May 2029", "fail"),
    ("Open to students graduating in Spring 2029.", "May 2029", "pass"),
    ("Open to students graduating in Spring 2029.", "May 2030", "fail"),
    ("Class of 2028 students only.", "May 2028", "pass"),
    ("Graduating no earlier than Winter 2027.", "May 2028", "pass"),
]


@pytest.mark.parametrize("sentence,graduation,expected", CASES)
def test_graduation_windows(sentence, graduation, expected):
    assert check_class_year({"graduation": graduation}, ROW, sentence)["status"] == expected


def test_no_dates_falls_back_to_degrees():
    verdict = check_class_year({"graduation": "May 2029"}, ROW, "Strong Python skills.")
    assert verdict["status"] == "pass" and "no graduation year" in verdict["evidence"]


@pytest.mark.parametrize("sentence,graduation,expected", [
    ("- Bachelor’s degree expected between Fall 2027 and Spring 2028", "May 2029", "fail"),   # Point72 SWE
    ("- Bachelor’s degree expected between Fall 2027 and Spring 2028", "May 2028", "pass"),
    ("- Pursuing a bachelor’s degree in Computer Science (grad date: Dec 2028 – Spring 2029)", "May 2028", "fail"),  # GCM
    ("- Pursuing a bachelor’s degree in Computer Science (grad date: Dec 2028 – Spring 2029)", "May 2029", "pass"),
    ("only considering individuals who will be graduating in December of 2027 or May/June of 2028", "May 2027", "fail"),  # Courier
])
def test_more_graduation_phrasings(sentence, graduation, expected):
    assert check_class_year({"graduation": graduation}, ROW, sentence)["status"] == expected
