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
    ("with a graduation date of December 2027 or later", "May 2030", "pass"),
    ("with a graduation date of December 2027 or later", "May 2027", "fail"),
    ("are graduating between Fall 2027 to Summer 2028.", "May 2027", "fail"),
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


# Class standing, for a Summer 2027 role. A May 2029 graduate is a sophomore in
# 2026-27 and a rising junior; a May 2028 graduate is a junior and a rising senior.
SUMMER_2027 = {"degrees": '["Bachelor\'s"]', "terms": '["Summer 2027"]'}


@pytest.mark.parametrize("sentence,graduation,expected", [
    ("Rising senior enrolled full time and pursuing a Bachelor’s in Computer Science", "May 2029", "fail"),  # Forward Networks
    ("Rising senior enrolled full time and pursuing a Bachelor’s in Computer Science", "May 2028", "pass"),
    ("- Rising junior, senior, or graduate student at the time of the internship", "May 2029", "pass"),
    ("- Enrollment in a bachelor’s program as a rising Sophomore, Junior, or Senior", "May 2029", "pass"),
    ("Undergraduate student (at least a rising senior) or enrolled in a Master's", "May 2029", "fail"),
    ("Undergraduate student (at least a rising senior) or enrolled in a Master's", "May 2027", "pass"),
    ("- Considered a Junior or Senior by credit hours", "May 2029", "fail"),
    ("- For undergraduate students, are in junior or senior standing.", "May 2028", "pass"),
    ("Who qualifies: Penultimate or final-year students completing a bachelor’s", "May 2029", "fail"),
    ("Undergraduate candidates should be entering their junior or senior year.", "May 2029", "pass"),
    ("Open to freshmen and sophomores, as well as juniors and seniors in college.", "May 2030", "pass"),
    ("- Students in their third year of undergrad", "May 2029", "fail"),
    ("Must be a sophomore or above.", "May 2029", "pass"),
    ("Must be a sophomore or above.", "May 2030", "fail"),
])
def test_class_standing(sentence, graduation, expected):
    assert check_class_year({"graduation": graduation}, SUMMER_2027, sentence)["status"] == expected


@pytest.mark.parametrize("sentence", [
    "You will be paired with a senior engineer who focuses on mentorship.",
    "Work with junior and senior engineers across the team.",
    "We give preference to students in their final year of study.",
])
def test_not_a_standing_requirement(sentence):
    verdict = check_class_year({"graduation": "May 2029"}, SUMMER_2027, sentence)
    assert verdict["status"] == "pass" and "no graduation year" in verdict["evidence"]


def test_fall_term_counts_the_school_year_it_is_in():
    fall = {"degrees": '["Bachelor\'s"]', "terms": '["Fall 2027"]'}
    # In fall 2027 a May 2029 graduate is a junior.
    assert check_class_year({"graduation": "May 2029"}, fall, "Must be a current junior.")["status"] == "pass"
