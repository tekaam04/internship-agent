"""
board.py - label what a posting says about who may work there, for the public board.

    labels(description) -> [{"label": "no_sponsorship", "quote": "We do not offer ..."}]

Plain rules, no model. A posting can have several labels, and each one carries the
employer's own sentence, word for word, so a reader can judge it themselves. No label
means the posting says nothing we recognize, which is not good news or bad news.

constraints.py answers a different question (can *this* student take the role?) for the
private agent, and does not use this file.
"""
from __future__ import annotations

import re

# Label -> the words shown on the page, in the order they are shown.
LABELS = {
    "offers_sponsorship": "Offers sponsorship",
    "no_sponsorship": "No sponsorship",
    "no_international_students": "Not open to international students",
    "citizen_or_us_person": "US citizens, permanent residents, or clearance",
    "export_control": "Export-control rules mentioned",
    "mentions_cpt_opt": "Mentions F-1, CPT, or OPT",
    "work_authorization": "Must be authorized to work",
    "unclear": "Unclear, read the wording",
}
QUOTE_CHARS = 500


def _any(*patterns: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.I)


# --- splitting into sentences, without changing a character ---------------------------
# A full stop after one of these does not end a sentence.
_ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|etc|vs|Inc|Corp|Ltd|Co|Dr|Mr|Ms|No|St|approx|C\.F\.R|U\.S\.C|a\.k\.a)|§)\.$",
                           re.I)
# "U.S." ends a sentence only when the next word clearly starts one ("in the U.S. We ...").
_US = re.compile(r"\bU\.S\.(?:A\.)?$")
_STARTER = re.compile(r"(?:We|The|This|These|If|It|You|Your|Our|At|In|As|To|For|Any|All|Please|Additionally|"
                      r"Applicants?|Candidates?|Verification|Visa|Must|Employment|[A-Z]\w+ (?:is|does|will|cannot))\b")
_STOP = re.compile(r"[.!?][)”\"*]*\s+(?=\S)")


def split_sentences(text: str) -> list[str]:
    """split_sentences - the sentences and bullet lines of a posting, exactly as written."""
    found = []
    for line in (text or "").split("\n"):
        start = 0
        for stop in _STOP.finditer(line):
            before, after = line[start:stop.end()].rstrip(), line[stop.end():]
            if _ABBREVIATION.search(before) or after[0].islower():
                continue
            if _US.search(before) and not _STARTER.match(after):
                continue
            found.append(before)
            start = stop.end()
        found.append(line[start:])
    return [s.strip() for s in found if s.strip()]


# --- the rules ------------------------------------------------------------------------
_USA = r"(?:U\.?S\.?A?\.?|United States)"
# Sentences that use these words for something else.
_NOISE = _any(
    r"equal[- ](?:employment[- ])?opportunit", r"regardless of", r"without regard", r"discriminat",
    r"protected (?:veteran|class|status|by)", r"E-Verify", r"Form I-9", r"Right To Work (?:Notice|Poster)",
    r"(?:company|employer)[- ]sponsored (?!work auth|visa|immigration)", r"sponsored One Medical",
    r"personal information", r"^\W*would you require", r"verify your eligibility", r"\bposter\b",
    r"^\W*(?:you can )?learn more about",
)
_REFUSE = r"(?:not|n't|unable to|cannot|never)"
_SPONSOR_NO = _any(
    rf"\b(?:do|does|did|will|can|could|are|is|am)\s?(?:not|n't)\b(?! obligated)[^.;]{{0,60}}\bsponsor",
    r"\bcan(?:not|['’]t)\b[^.;]{0,40}\bsponsor", r"\bwon['’]t\b[^.;]{0,40}\bsponsor",
    r"\bunable to\b[^.;]{0,60}\bsponsor", r"\bno (?:visa |immigration |employment )?sponsorship",
    r"\bwithout\b[^.;]{0,60}\bsponsorship", r"\bineligible for (?:\w+ )?sponsorship",
    r"\bsponsorship\b[^.;]{0,40}\b(?:unavailable|not (?:available|offered|provided|eligible|possible))",
    r"\brequiring (?:visa )?sponsorship\b[^.]{0,60}\bnot eligible",
    r"\bnot (?:open to|eligible for|require|requiring|need)\b[^.;]{0,40}\bsponsor",
    r"\bnot (?:sponsoring|be sponsoring)\b", r"\bnot able to sponsor",
)
_SPONSOR_YES = _any(
    r"\bwe (?:do |can |will |also |happily )*sponsor\b", r"\b(?:happy|able|willing|open) to (?:sponsor|support\w* visas?)",
    r"\bopen to supporting visas?", r"\bwe (?:can |do )?support visas?\b",
    r"\bsponsorship (?:is )?(?:available|offered|provided)", r"\bsponsorship for eligible",
    r"\b(?:offer|provide)s? (?:visa |immigration )?sponsorship",
    r"\brequiring visa sponsorship are welcome", r"\bsponsor visa['’]?s if needed",
    r"^[-*•]\s*visa sponsorship\W*$",   # a bullet in a list of benefits, not a heading
    r"\bsupport available, with immigration counsel", r"\bvisa sponsorship where applicable",
)
_NO_INTERNATIONAL = _any(
    r"\bunable to (?:host|hire|consider|accept)\b[^.]{0,40}\b(?:international students?|student visas?)",
    r"\binternational students are not eligible",
)
# Citizenship or US-person rules, including the short bullets "US Citizen" and "U.S. Person Required".
_CITIZEN = _any(
    rf"\b(?:must|required|requires?|only|need to|has to|shall|hire)\b[^.;]{{0,30}}(?:[^;]{{0,90}})\b{_USA} (?:citizen|national|person)",
    rf"\b{_USA} (?:citizenship|person status|persons?)\b[^.;]{{0,60}}\brequired\b",
    rf"\b{_USA} person status \(", rf"\brequire “?{_USA} person",
    rf"^\W*(?:an? )?{_USA} (?:citizen(?:ship)?|person)\b(?!s| [Rr]equirement\W*$)(?!.*\bmeans\b)",
    r"\b(?:citizenship|permanent residen(?:cy|t status))\b[^.;]{0,40}\brequired\b",
)
_CLEARANCE = re.compile(r"\bclearance\b", re.I)
# Words that make a citizenship or clearance sentence a preference or a possibility.
_OPTIONAL = _any(r"\bplus\b", r"\bprefer", r"\bdesired\b", r"\bbeneficial\b", r"\bnot required\b", r"\bopportunity to pursue")
_POSSIBLE = _any(r"\bmay (?:also )?(?:be required|require|be contingent)", r"\bcertain roles\b", r"\bif the position is so\b",
                 r"\bincluding any citizenship\b", r"^\W*for \w+:")
_EXPORT = _any(r"\bexport[- ](?:control|regulation|licen[sc]|law|administration)", r"\bexport of controlled",
               r"\bITAR\b", r"\bInternational Traffic in Arms", r"\bcontrolled for export", r"\bdeemed export", r"\bnational security-rel")
# Capitals only: "opt out of SMS messages" is not OPT, and CPT is also a machine-learning term.
_CPT = re.compile(r"\bF-?1\b|\bJ-?1\b|\bOPT\b|\bPre-Opt\b|\b[Cc]urricular [Pp]ractical [Tt]raining\b|"
                  r"\bCPT\b")
_MACHINE_LEARNING = re.compile(r"\b(?:SFT|LLMs?|language models?|post-training|fine-tun\w+)\b", re.I)
_AUTHORIZED = _any(
    r"\bauthori[sz]ed (?:to|for) (?:lawfully |legally )?(?:work|be employed|employment|do an internship|begin work)",
    r"\b(?:authori[sz]ation|authority|eligib(?:le|ility)|(?:have|hold|legal|existing|permanent|the|full) right|entitled) "
    r"to (?:lawfully |legally )?work", r"^\W*right to work in (?:the )?\w+", r"\beligible for employment in\b",
    r"\b(?:have|hold|has|obtain|secure|maintain|possess|valid|required)\b[^;]{0,30}\b(?:work|employment) authori[sz]ation",
)
_UNCLEAR = _any(
    r"\bmay but is not obligated to sponsor", r"\bsponsorship\b[^.]{0,90}\bmay be available",
    r"\bmay not be able to employ", r"\bCandidates of any nationality", r"\bdifferent immigration and work-authorization",
    r"\brequiring visa sponsorship\b.*\bencourage you to apply",
    r"\brelocation\b.*\bincluding visa sponsorship", r"\bmandating U\.S\. immigration status", r"\bsponsorship is limited to",
)


def _sentence_labels(sentence: str) -> list[str]:
    """_sentence_labels - the labels one sentence supports (may be none)."""
    if _NO_INTERNATIONAL.search(sentence):
        return ["no_international_students"]
    if _UNCLEAR.search(sentence):
        return ["unclear"]
    if _NOISE.search(sentence):
        return []
    found = []
    if re.search(r"\bexport licen[sc]e", sentence, re.I):
        pass   # "unable to sponsor export licenses" is not about visas
    elif _SPONSOR_NO.search(sentence):
        found.append("no_sponsorship")
    elif _SPONSOR_YES.search(sentence):
        found.append("offers_sponsorship")
    citizen, clearance = _CITIZEN.search(sentence), _CLEARANCE.search(sentence)
    if (citizen or clearance) and not re.match(r"^\W*clearance requirements?\W*$", sentence, re.I):
        # "Must be a U.S. Person ...; clearance may be required" is still a firm rule.
        firm = re.split(r";", sentence)[0]
        if _OPTIONAL.search(sentence):
            # "Clearance is preferred (U.S. citizenship required)" says both things.
            if re.search(r"citizenship required", sentence, re.I):
                found.append("unclear")
        elif _POSSIBLE.search(firm):
            found.append("unclear")
        else:
            found.append("citizen_or_us_person")
    if "citizen_or_us_person" not in found and _EXPORT.search(sentence) and len(sentence.split()) >= 5:
        found = [f for f in found if f != "unclear"] + ["export_control"]
    if _CPT.search(sentence) and not _MACHINE_LEARNING.search(sentence):
        found.append("mentions_cpt_opt")
    # "Students authorized to work under CPT are welcome" is not a requirement.
    welcome = "mentions_cpt_opt" in found and not re.search(r"\bmust\b|\brequire", sentence, re.I)
    if _AUTHORIZED.search(sentence) and not welcome:
        found.append("work_authorization")
    return found


def _quote(sentence: str) -> str:
    """_quote - the sentence without its bullet, cut at a word if it is very long."""
    sentence = re.sub(r"^(?:[-*•·]\s*)+", "", sentence).strip()
    if len(sentence) <= QUOTE_CHARS:
        return sentence
    return sentence[:QUOTE_CHARS].rsplit(" ", 1)[0] + "…"


def labels(description: str | None) -> list[dict]:
    """labels - what a posting says about sponsorship, citizenship, and permission to work.

    Parameters:
        description (str | None): The full posting text.

    Returns:
        list[dict]: ``label`` (a key of LABELS) and ``quote`` (the first sentence that
        supports it), at most one per label, in the order of LABELS. Empty if the
        posting says nothing we recognize.

    Description:
        Weaker labels are left out when a stronger one already says more: "must be
        authorized to work" beside a sponsorship or citizenship rule, "export control"
        beside a citizenship rule, and "unclear" beside a firm label.
    """
    quotes: dict[str, str] = {}
    for sentence in split_sentences(description):
        for label in _sentence_labels(sentence):
            quotes.setdefault(label, _quote(sentence))
    firm = {"offers_sponsorship", "no_sponsorship", "no_international_students", "citizen_or_us_person"}
    if firm & quotes.keys():
        quotes.pop("work_authorization", None)
        quotes.pop("unclear", None)
    if "citizen_or_us_person" in quotes:
        quotes.pop("export_control", None)
    return [{"label": label, "quote": quotes[label]} for label in LABELS if label in quotes]
