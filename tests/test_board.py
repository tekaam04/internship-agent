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


# --- one role of board.json -----------------------------------------------------------
def _posting(**changed):
    return {"title": "Software Engineer Intern", "company": "acme-robotics", "location": "Boston, MA",
            "deadline": None, "description": "Build things.",
            "api_url": "https://api.lever.co/v0/postings/acme-robotics/1?mode=json", **changed}


def test_record_takes_everything_from_the_employers_posting():
    text = "We do not offer visa sponsorship.\n- Must graduate between December 2027 and June 2028."
    role = board.record("id1", "https://jobs.lever.co/acme-robotics/1",
                        _posting(title=" Software  Engineer Intern ", description=text), "2026-12-29")
    assert role == {
        "id": "id1", "company": "Acme Robotics", "title": "Software Engineer Intern", "category": "Software",
        "location": "Boston, MA", "places": ["us"], "url": "https://jobs.lever.co/acme-robotics/1",
        "labels": [{"label": "no_sponsorship", "quote": "We do not offer visa sponsorship."}],
        "class_year": ["Must graduate between December 2027 and June 2028."],
        "deadline": None, "checked_on": "2026-12-29"}


@pytest.mark.parametrize("given, kept", [
    ("2027-01-08T20:00:00-05:00", "2027-01-08T20:00:00-05:00"), ("rolling", None), ("1/2/2027", None), (None, None)])
def test_only_a_clear_deadline_is_kept(given, kept):
    assert board.record("a", "https://x.co", _posting(deadline=given), "2026-12-29")["deadline"] == kept


@pytest.mark.parametrize("sentence", [
    "- Graduating in 2028.",
    "- 2027/2028 Graduation Date",
    "- Bachelor’s degree expected between Fall 2027 and Spring 2028",
    "- Class of 2028 pursuing a degree in Computer Science or related field",
    "- A rising senior pursuing a BS computer science or related field",
    "- For undergraduate students, are in junior or senior standing.",
    "Candidates must be in their penultimate year, studying Computer Science.",
    "- Have completed at least the 2nd year of a relevant degree.",
])
def test_class_year_sentences(sentence):
    assert board.class_year(sentence) == [sentence.removeprefix("- ")]


@pytest.mark.parametrize("sentence", [
    "- Communicate and present findings and recommendations to senior management",
    "You will work closely with Junior and Senior Traders to learn automated trading.",
    "- You’ll report to a Senior Product Manager and help the team test features.",
    "We are seeking graduate students to join our team for an internship during the summer of 2027.",
    "- Software Engineering Intern/Freshman/Sophomore: $30.00/hour",
    "Dr. Myers was inducted into the Hall of Fame, Class of 2026.",
    "The median customer saves 7.5% in their first year.",
])
def test_not_class_year_sentences(sentence):
    assert board.class_year(sentence) == []


def test_at_most_two_class_year_sentences_word_for_word():
    text = "Graduating in 2028. Rising senior standing preferred.\nMust graduate by August 2028."
    assert board.class_year(text) == ["Graduating in 2028.", "Rising senior standing preferred."]


@pytest.mark.parametrize("title, expected", [
    ("Software Engineer Intern (Summer 2027)", "Software"),
    ("Software Engineer Intern, Machine Learning", "AI and machine learning"),
    ("Data Science Intern", "Data and analytics"),
    ("Quantitative Trader Intern", "Quant and trading"),
    ("Quantum Hardware Internship", "Hardware and embedded"),   # not "quant"
    ("AI Product Manager Intern", "Product"),
    ("Product Engineering Intern", "Other engineering"),
    ("Robotics Software Engineer Intern", "Robotics and autonomy"),
    ("Data Science Co-Op (Embedded Science Team)", "Data and analytics"),
    ("Special Projects Intern", "Other"),
])
def test_category(title, expected):
    assert board.category(title) == expected and expected in board.CATEGORIES


@pytest.mark.parametrize("location, expected", [
    ("San Jose, CA", ["us"]),
    ("san francisco (dogpatch)", ["us"]),
    ("IL-Bloomington; WI-SunPrairie", ["us"]),
    ("Toronto, ON, CA", ["canada"]),              # CA is Canada here
    ("Berkeley, California or Montreal, Canada", ["us", "canada"]),
    ("Pittsburgh, PA or Remote (US)", ["us", "remote"]),
    ("Remote", ["remote"]),
    ("London, NYC", ["us", "other"]),
    ("Cambridge, England", ["other"]),
    ("In-Office", ["other"]),
])
def test_places(location, expected):
    assert board.places(location) == expected


GREENHOUSE = "https://boards-api.greenhouse.io/v1/boards/{}/jobs/1?content=true"


@pytest.mark.parametrize("api_url, given, expected", [
    ("https://api.lever.co/v0/postings/hudson-pacific-properties/1?mode=json", "", "Hudson Pacific Properties"),
    ("https://api.ashbyhq.com/posting-api/job-board/field-ai", "", "Field AI"),
    ("https://api.ashbyhq.com/posting-api/job-board/CesiumAstro", "", "CesiumAstro"),
    ("https://api.ashbyhq.com/posting-api/job-board/skyband%20systems", "", "Skyband Systems"),
    ("https://api.lever.co/v0/postings/cfsenergy/1?mode=json", "", "Commonwealth Fusion Systems"),   # table
    (GREENHOUSE.format("keyfactor"), "Keyfactor, Inc. Campus Recruiting", "Keyfactor"),
    (GREENHOUSE.format("perpay"), "Perpay - Career's Page", "Perpay"),
    (GREENHOUSE.format("janestreet"), "Jane Street", "Jane Street"),
    (GREENHOUSE.format("trillium"), "Open Roles", "Trillium"),
    (GREENHOUSE.format("cssmerge"), "ATOMS", "Atoms"),   # the same company as the "atoms" board
    (GREENHOUSE.format("new-co"), "Internships", "New Co"),   # nothing left: use the code
])
def test_company(api_url, given, expected):
    assert board.company({"api_url": api_url, "company": given}) == expected
