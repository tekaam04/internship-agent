"""
test_board.py - the public board's labels, checked on sentences from real postings.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import board  # noqa: E402

CASES = json.loads((Path(__file__).parent / "label_cases.json").read_text())


def _names(text):
    return [found["label"] for found in board.labels(text)]


@pytest.mark.parametrize("text, expected", [
    ("We do not offer visa sponsorship at this time.", ["no_sponsorship"]),
    ("- Must be legally authorized to work in the United States without the need for employment "
     "sponsorship, now or at any time in the future", ["no_sponsorship"]),
    ("- We do sponsor and take over sponsorship of employment visas for this role.", ["offers_sponsorship"]),
    ("- Candidates requiring visa sponsorship are welcome to apply", ["offers_sponsorship"]),
    ("- Visa Sponsorship", ["offers_sponsorship"]),      # a bullet under "Internship Benefits"
    ("Visa Sponsorship", []),                            # a heading
    # May sponsor, but promises nothing.
    ("- Visa Sponsorship: Lucid may but is not obligated to sponsor foreign national employees "
     "requiring company sponsorship for U.S employment authorization.", ["unclear"]),
    # About export licenses, not visas.
    ("We are unable to sponsor or obtain export licenses for this role.", ["export_control"]),
    ("- Please note we are unable to host international students", ["no_international_students"]),
    ("- Must be a U.S. citizen.", ["citizen_or_us_person"]),
    ("- US Citizen", ["citizen_or_us_person"]),
    ("- U.S. permanent residency required", ["citizen_or_us_person"]),
    ('Work Authorization Requirement: Due to the nature of our business and compliance with federal '
     'regulations, all candidates must be a "U.S. Person".', ["citizen_or_us_person"]),
    ("- Active US Security clearance, or eligibility and willingness to obtain a US Security clearance, "
     "is beneficial but not required.", []),
    ("US Citizenship may be required for certain project assignments involving security clearance.", ["unclear"]),
    ("This offer of employment is contingent upon the applicant being eligible to access U.S. "
     "export-controlled technology.", ["export_control"]),
    ("ITAR Requirements", []),
    ("Learn more about the ITAR here.", []),
    ("This employer will not sponsor applicants for work visas for this position (ex: H-1B, "
     "F-1/CPT/OPT, O-1, E-3, TN, J, etc.).", ["no_sponsorship", "mentions_cpt_opt"]),
    ("DoorDash does not support students on J-1 visas at this time.", ["mentions_cpt_opt"]),
    ("We welcome applications from all qualified candidates, including international students "
     "authorized to work under CPT or OPT.", ["mentions_cpt_opt"]),
    ("You may opt out of SMS communications at any time by replying STOP.", []),
    ("- Design high-quality post-training runs (CPT, SFT, RL).", []),
    ("- Exposure to instrument-control protocols or libraries such as SCPI, VISA, REST, or gRPC.", []),
    ("- Authorized to work in the United States", ["work_authorization"]),
    ("We are committed to equal employment opportunity regardless of race, color, citizenship, "
     "disability, or Veteran status.", []),
    ("- Monthly company-sponsored lunches and/or outings.", []),
    ("This employer participates in E-Verify and will provide the federal government with your Form I-9 "
     "information to confirm that you are authorized to work in the U.S.", []),
    ("", []),
    (None, []),
])
def test_labels(text, expected):
    assert _names(text) == expected


def test_reviewed_sentences_keep_their_labels():
    """Every distinct sentence found on 2026-12-29, with the labels agreed after review."""
    changed = {c["sentence"]: (c["labels"], _names(c["sentence"])) for c in CASES
               if _names(c["sentence"]) != c["labels"]}
    assert changed == {}


def test_one_posting_can_have_several_labels_and_weaker_ones_are_dropped():
    text = ("Applicants must be authorized to work in the U.S. We will not sponsor new visas. "
            "F-1 students on CPT or OPT are welcome.")
    assert board.labels(text) == [
        {"label": "no_sponsorship", "quote": "We will not sponsor new visas."},
        {"label": "mentions_cpt_opt", "quote": "F-1 students on CPT or OPT are welcome."}]


def test_quotes_are_exact_and_keep_us_abbreviations_whole():
    text = ("About us.\n- Applicants must be a U.S. citizen or national, or a refugee under 8 U.S.C. § 1157. "
            "Apply now!")
    [found] = board.labels(text)
    assert found["quote"] == "Applicants must be a U.S. citizen or national, or a refugee under 8 U.S.C. § 1157."
    assert found["quote"] in text


def test_a_very_long_quote_is_cut_at_a_word():
    text = "We do not offer visa sponsorship " + "for this position " * 60
    [found] = board.labels(text)
    assert found["quote"].endswith("…") and len(found["quote"]) <= board.QUOTE_CHARS + 1
    assert found["quote"][:-1] in text and text[len(found["quote"]) - 1] == " "
