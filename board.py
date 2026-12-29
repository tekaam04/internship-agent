"""
board.py - label what a posting says about who may work there, for the public board.

    labels(description) -> [{"label": "no_sponsorship", "quote": "We do not offer ..."}]
    record(listing_id, url, posting, checked_on) -> one role of board.json

Plain rules, no model. A posting can have several labels, and each one carries the
employer's own sentence, word for word, so a reader can judge it themselves. No label
means the posting says nothing we recognize, which is not good news or bad news.

constraints.py answers a different question (can *this* student take the role?) for the
private agent, and does not use this file.
"""
from __future__ import annotations

import re
from urllib.parse import unquote

from deadlines import parse_deadline
from locations import CANADA_PROVINCES, STATE_CODES, US_STATES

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


# --- class year -----------------------------------------------------------------------
CLASS_YEAR_SENTENCES = 2
_YEAR = r"(?:20[2-3]\d|['’]2\d)\b"
# A graduation date: "graduating in 2028", "2027/2028 Graduation Date", "Class of 2028".
# "Undergraduate" and "graduate students ... summer of 2027" are not graduation dates.
_GRADUATES = r"\b(?:graduating|graduation|graduated|graduate(?= (?:in|by|before|between|after|from|with|on|date|year)\b)|grad (?:date|year))\b"
_GRADUATION = _any(
    rf"{_GRADUATES}.*{_YEAR}", rf"{_YEAR}.{{0,20}}{_GRADUATES}", rf"\bclass of {_YEAR}", rf"\bto graduate\b.*{_YEAR}",
    rf"\b(?:degree|studies)\b.{{0,20}}\bexpected\b.*{_YEAR}",
    rf"\bexpect(?:ed|ing) to (?:complete|finish|attain|receive|obtain|earn)\b.*\bdegree\b.*{_YEAR}",
)
_NTH = r"(?:first|second|third|fourth|final|penultimate|1st|2nd|3rd|4th)"
_CLASS = r"(?:freshm[ae]n|sophomores?|juniors?|seniors?)"
# Class standing. "Senior" and "junior" are also job levels ("present to senior
# management"), so each form needs a word that is only used about students.
_CLASS_STANDING = _any(
    rf"\b(?:rising|upcoming|current|entering (?:their|your|the)?) ?{_CLASS}\b(?! (?:engineer|developer|manager|leader|staff))",
    rf"\b{_CLASS}(?:,? (?:or|and|/) |, |/)(?:an? |rising )?(?:{_CLASS}|MS|master|graduate student)",
    rf"\b{_CLASS} (?:year|standing|undergraduate|by credit)", rf"\b(?:as|currently) an? {_CLASS} (?:pursuing|in|enrolled|or)\b",
    rf"\ban? {_CLASS} (?:pursuing|enrolled)\b", rf"\bfor (?:current )?{_CLASS} who\b",
    r"\bpenultimate\b", rf"\b{_NTH}[- ]year\b.{{0,30}}\b(?:students?|undergraduates?|ph\.?d|master|bachelor)",
    rf"\b{_NTH}[- ]year (?:of|or beyond of) .{{0,40}}\b(?:study|studies|undergrad\w*|school|university|degree|program|master|bachelor|ph\.?d)",
    rf"\bcompleted (?:at least )?(?:the|your|their) {_NTH} year\b", r"\bcompleted\b.*\bsemesters\b",
    r"\bfinal years? of (?:a |your |their )?(?:bachelor|master|study|undergraduate)", r"\bentering (?:their|your|the) final year\b",
)
# An award, a list of programmes, a pay table, and job levels ("junior and senior traders").
_NOT_CLASS_YEAR = _any(r"\bhall of fame\b", r"\bprogrammes offered\b", r"\$\d",
                       r"\b(?:junior|senior) (?:\w+ )?(?:traders?|staff|engineers?|colleagues)\b")


def class_year(description: str | None) -> list[str]:
    """class_year - up to two sentences that give a graduation date or class standing.

    Word for word, in posting order. There is no verdict: the reader's own year is unknown.
    """
    found = []
    for sentence in split_sentences(description):
        if _NOT_CLASS_YEAR.search(sentence):
            continue
        if _GRADUATION.search(sentence) or _CLASS_STANDING.search(sentence):
            quote = _quote(sentence)
            if quote not in found:
                found.append(quote)
    return found[:CLASS_YEAR_SENTENCES]


# --- category -------------------------------------------------------------------------
_SOFTWARE = (r"\bsoftware\b|\bSWE\b|\bdevelop(?:er|ment engineer)\b|\bprogrammer\b|full[- ]?stack|back[- ]?end|"
             r"front[- ]?end|\bandroid\b|\biOS\b|\bweb\b|\bcompiler\b|forward deployed|member of technical staff|"
             r"\bMTS\b|\bmiddleware\b|\bgame(?:play)? engineer|\bruntime\b|\bcloud\b|\bUI engineer|computer science|"
             r"\bd[ée]velopp?e(?:ment|ur)\b")
# The first rule that matches the title decides, so the narrower fields come first.
_CATEGORIES = [(name, re.compile(rule, re.I)) for name, rule in (
    ("Quant and trading", r"\bquant(?:s|itative|repreneur)?\b|\btrad(?:er|ing)\b|\balgorithmic dev|financial engineering"),
    ("Product", r"\bproduct (?:manage|intern|own|strateg|operat|analyst|builder|innovation)|- product$|\bAPM\b(?! predictive)"),
    ("Hardware and embedded",
     r"\bhardware\b|\belectr(?:ical|onics?|omechanical)\b|\bfirmware\b|\bembedded\b(?! science)|\bFPGA\b|\bASIC\b|"
     r"\banalog\b|\bAMS\b|\bdigital (?:design|verification)|\bdesign verification|\bDV engineer|\bRTL\b|\bsilicon\b|"
     r"\bSoC\b|\bCPU arch|\bRISC-V\b|\bchip\b|\bphysical design|\bDFT\b|\bECC\b|\bserdes\b|\bPCB\b|\bRF\b|\bSI/PI\b|"
     r"\bsignal integrity|\bwireless\b|\bPHY\b|\boptic(?:al|s)\b|\bPIC design|\blaser\b|\bSSD\b|\bHBM\b|\bdatapath\b|"
     r"\bvalidation\b|\bATE engineer|\bpackag(?:e|ing)\b|\bavionics\b|\bemulation\b|\bsensor|\b(?:chip|system) architecture"),
    ("Robotics and autonomy",
     r"\brobot|\bautonom(?:y|ous)\b|\bautomated driving|\binteractive driving|\bperception\b|\bmotion planning|\bGNC\b|"
     r"\bguidance, navigation|\bstate estimation|\bmechatronics\b|\bmanipulation\b|\bADAS\b"),
    ("Data and analytics",
     rf"^(?!.*(?:{_SOFTWARE})).*(?:\bdata (?:scien|engineer|analy|&|and|infra|platform|govern)|\banalytics?\b|\banalyst\b|"
     r"\bbusiness intelligence|\binsights\b)"),
    ("AI and machine learning",
     r"\bAI\b|\bAI/|\bmachine learning\b|\bML\b|\bdeep learning\b|\bcomputer vision\b|\bLLMs?\b|\bfoundation models?\b|"
     r"\bagent(?:ic)?\b|\breinforcement learning|\bRL\b|\bpost-training|\bpretraining|\binference\b|\bapplied scientist|"
     r"\bworld model|\bmultimodal\b|\binterpretability"),
    ("Software", _SOFTWARE),
    ("Research", r"\bresearch|\bscientist\b|\bfellow|\bresiden(?:t|cy)\b|\bpostdoc|\bPhD\b|\bscience intern"),
    ("Data and analytics", r"\bdata\b|\bGIS\b|\bgeographic information"),
    ("Other engineering", r"\bengineer|\btechnolog|\btechnical\b|\bmodeling\b|\bsimulation\b|\bsystems?\b|\bIT\b|\bproduct dev"),
)]
CATEGORIES = [*dict.fromkeys(name for name, _ in _CATEGORIES), "Other"]


def category(title: str) -> str:
    """category - the field of a role, from its title alone."""
    return next((name for name, rule in _CATEGORIES if rule.search(title)), "Other")


# --- place ----------------------------------------------------------------------------
PLACES = ("us", "canada", "remote", "other")
_PROVINCE = r"(?:Ontario|Qu[ée]bec|British Columbia|Alberta|Manitoba|Saskatchewan|Nova Scotia|New Brunswick)"
_CANADA = re.compile(
    rf"(?:\b(?:Toronto|Montr[ée]al|Vancouver(?!, WA)|Ottawa|Calgary|Kitchener|Waterloo|Edmonton|Winnipeg|Halifax)\b|"
    rf"\b{_PROVINCE}|,\s*(?:{'|'.join(sorted(CANADA_PROVINCES))})\b|\bCanada\b)"
    rf"(?:[\s,.]+(?:{'|'.join(sorted(CANADA_PROVINCES))}|{_PROVINCE})\b)?(?:[\s,]+(?:Canada|CA)\b)?")
_ELSEWHERE = re.compile(
    r"\b(?:UK|U\.K\.|United Kingdom|England|Scotland|Wales|London|Bristol|Oxford|Edinburgh|Manchester|Cardiff|Ireland|Dublin|"
    r"France|Paris|Nantes|Germany|Berlin|Munich|Spain|Barcelona|Madrid|Netherlands|Amsterdam|Belgium|Brussels|Antwerp|"
    r"Switzerland|Zurich|Denmark|Aarhus|Poland|Warsaw|Wroc[łl]aw|Hungary|Budapest|Israel|Tel Aviv|India|Bangalore|Bengaluru|"
    r"Singapore|Hong Kong|Japan|Tokyo|China|Shanghai|Beijing|Taiwan|Korea|Seoul|Australia|Sydney|Dubai|United Arab Emirates|"
    r"Mexico(?! City, MO)|Brazil)\b")
_US_CITIES = (r"San Francisco|SF|Bay Area|San Jose|San Mateo|San Diego|Palo Alto|Los Altos|Los Angeles|LA|Mountain View|Santa Clara|"
              r"Sunnyvale|Menlo Park|Redwood City|Berkeley|Emeryville|Fremont|Scotts Valley|Long Beach|Pleasanton|New York|NYC|"
              r"Brooklyn|Boston|Seattle|Kirkland|Bellevue|Redmond|Chicago|Austin|Houston|Dallas|Denver|Boulder|Atlanta|Miami|"
              r"Philadelphia|Pittsburgh|Indianapolis|Ann Arbor|Charlottesville|Ashburn|Detroit|Minneapolis|Nashville|Phoenix|"
              r"Salt Lake City|Portland|Raleigh|Durham|Baltimore")
_IN_US = re.compile(
    rf"\b(?:US|USA|U\.S\.(?:A\.)?|United States|{'|'.join(s.title() for s in US_STATES)}|D\.C|{_US_CITIES})(?![\w])|"
    rf"(?:(?<=[\s,(])|^)(?:{'|'.join(sorted(STATE_CODES))})(?=$|[\s,;()-])")


def places(location: str) -> list[str]:
    """places - which place filters a posting's location belongs to.

    Parameters:
        location (str): As the employer wrote it, e.g. "London, NYC" or
            "Pittsburgh, PA or Remote (US)".

    Returns:
        list[str]: One or more of PLACES. "other" covers other countries and
        locations that name no place we recognize ("In-Office").
    """
    found = set()
    if re.search(r"\bremote\b", location, re.I):
        found.add("remote")
    rest, canada = _CANADA.subn(" ", location)   # so the "CA" of "Toronto, ON, CA" is not California
    if canada:
        found.add("canada")
    # "Cambridge, England" and "New England, US": what is left after other countries.
    rest, elsewhere = _ELSEWHERE.subn(" ", rest)
    if elsewhere:
        found.add("other")
    if _IN_US.search(rest) or _IN_US.search(rest.title()) and not elsewhere:
        found.add("us")
    return [p for p in PLACES if p in found] or ["other"]


# --- company --------------------------------------------------------------------------
# Job board code -> company, where the board's own words don't give a readable name.
COMPANY_NAMES = {
    # Lever and Ashby
    "1x": "1X", "acronaviation": "Acron Aviation", "horizon3ai": "Horizon3.ai", "kos.ai": "kos.ai",
    "thea.energy": "Thea Energy",
    "airspace-intelligence.com": "Air Space Intelligence", "allpurpose": "All Purpose",
    "anthelioncap": "Anthelion Capital", "architect": "Architect Labs", "ariesglobal": "Aries Global",
    "axiommath": "Axiom Math", "barnes": "Barnes & Thornburg", "basis-research": "Basis Research Institute",
    "bayesianhealth": "Bayesian Health", "blp-digital": "BLP Digital", "bosonai": "Boson AI",
    "bridgeneurotech": "Bridge Neurotech", "camstex": "CAMS", "cfsenergy": "Commonwealth Fusion Systems",
    "chartahealth": "Charta Health", "cirrus": "Cirrus Logic", "clovirtualfashion": "CLO Virtual Fashion",
    "cobot": "Collaborative Robotics", "cocodelivery": "Coco Robotics", "coderabbit": "CodeRabbit",
    "conductorai": "ConductorAI", "constellationspace": "Constellation Space", "cowboyspace": "Cowboy Space",
    "crestoperations": "Crest Industries", "ctgt": "CTGT", "designrulesco": "The Design Rules Company",
    "dodmg": "HRL Laboratories", "droyd": "Droyd Robotics", "dynamiccatholic": "Dynamic Catholic",
    "emersoncollective": "Emerson Collective", "epwealth": "EP Wealth Advisors",
    "esrtreit": "Empire State Realty Trust", "evr": "Elk Valley Resources", "fireworkhq": "Firework",
    "fsh": "FSH Technologies", "futo-org": "FUTO", "genmd": "GenMD", "graymatter-robotics": "GrayMatter Robotics",
    "hadrian-automation": "Hadrian", "happyrobot.ai": "HappyRobot", "hcompany": "H Company",
    "hoyoverse": "HoYoverse", "hud": "HUD", "ifm-us": "Institute of Foundation Models", "k-id": "k-ID",
    "kepler": "Kepler Communications", "kira": "Kira Learning", "light-inc": "Light",
    "machinacognita": "Machina Cognita Technologies", "makermaker.ai": "MakerMaker", "matchgroup": "Match Group",
    "maticrobots": "Matic", "mossrobotics": "Moss", "multiplylabs": "Multiply Labs", "nexttoken": "NextToken",
    "normalcomputing": "Normal Computing", "odysseyml": "Odyssey", "onerobot": "One Robot", "openmind": "OpenMind",
    "opusclip": "OpusClip", "overviewenergy": "Overview Energy", "pangramlabs": "Pangram Labs",
    "parallelwireless": "Parallel Wireless", "pentagrp": "Penta Group", "philolabs": "Philo Labs",
    "phoebe-work": "Phoebe", "physicalintelligence": "Physical Intelligence", "questanalytics": "Quest Analytics",
    "redwoodresearch": "Redwood Research", "regent": "REGENT", "reviserobotics": "Revise Robotics",
    "rivianvw.tech": "Rivian and Volkswagen Group Technologies", "rosaiclabs": "RosaicLabs",
    "runlaminar": "Laminar", "sfdata": "San Francisco Data", "shield": "Shield AI",
    "shopback-2": "ShopBack", "shyftlabs": "ShyftLabs", "silnahealth.com": "Silna Health",
    "simberobotics": "Simbe Robotics", "solopulseco": "SoloPulse", "spaice-tech": "SPAICE",
    "spineandsportsmed": "SportsMed Physical Therapy", "standinsurance": "Stand Insurance",
    "stradaeducation": "Strada Education Foundation", "superhuman platform inc": "Superhuman",
    "tahoebio-ai": "Tahoe Therapeutics", "telus-digital": "TELUS Digital", "tracelabs": "Trace Labs",
    "tri": "Toyota Research Institute", "tryroam": "Roam", "twin-so": "Twin Labs", "until": "Until Labs",
    "virginiagreen": "Virginia Green", "voleon": "The Voleon Group", "winklevosscapital": "Winklevoss Capital",
    "withpace": "Pace", "worldengine": "WorldEngine AI", "worldmechanics": "World Mechanics",
    "woven-by-toyota": "Woven by Toyota",
    # Greenhouse accounts named for a program, or by initials
    "eqtcorporation": "EQT Corporation",
    "asteraearlycareer2027": "Astera Labs", "axontalentcommunity": "Axon", "c3ascend": "C3 AI",
    "chicagotradingcampus": "Chicago Trading Company", "cssmerge": "Atoms",
    "ctccampusboard": "Chicago Trading Company", "clear": "CLEAR", "clevelandguardiansbops": "Cleveland Guardians",
    "dominodatalab": "Domino Data Lab", "dsa-coop": "Data Systems Analysts", "eginterns": "E-gineering",
    "fccincinnati": "FC Cincinnati", "flagshippioneeringinc": "Flagship Pioneering",
    "forwardnetworks": "Forward Networks", "fspco-op012325": "Flagship Pioneering", "gsacapital": "GSA Capital",
    "hyannisportresearch": "HPR (Hyannis Port Research)", "iconiqhandshake": "ICONIQ Capital",
    "idmeuniversityrecruiting": "ID.me", "echodyneinternships": "Echodyne",
    "krollbondratingagency": "KBRA (Kroll Bond Rating Agency)", "nyisocoops": "New York ISO",
    "nyisointernships": "New York ISO", "patientpointinviteonly": "PatientPoint", "planetlabs": "Planet Labs",
    "studentinternships": "ISO New England", "studentprogram": "Esri", "summer2027": "BETA Technologies",
    "summer_intern_program": "Endeavour", "t2earlycareers": "Take-Two Interactive",
    "tenstorrentuniversity": "Tenstorrent", "trillium": "Trillium",
}
_SMALL_WORDS = {"ai": "AI", "by": "by", "us": "US", "and": "and"}
# What Greenhouse accounts add to the name: "Keyfactor, Inc. Campus Recruiting".
_BOARD_WORDS = re.compile(
    r"(?:[\s,–-]+|^)(?:\(university\)|(?:early |campus |university |student )*(?:careers?(?:['’]s)?(?: page)?|recruit(?:ing|ment)|"
    r"internships?(?: programmes?| program)?|co-?ops?|jobs?(?: board)?|open roles|talent community))\s*$", re.I)
_LEGAL = re.compile(r",?\s+(?:Inc|LLC|LLP|Ltd|Corp|Corporation)\.?$")
_BOARD_CODE = re.compile(r"/(?:boards|postings|job-board)/([^/?]+)")


# Job board codes to leave off the board: accounts that are not real employers, and
# employers who ask to be removed. "salesdemo-jr" is Lever's own sales demo.
BLOCKED_BOARDS = {"salesdemo-jr"}


def blocked(posting: dict) -> bool:
    """blocked - whether a posting from ``sources.fetch_posting`` is on a board we leave out."""
    found = _BOARD_CODE.search(posting.get("api_url") or "")
    return bool(found) and unquote(found.group(1)).lower() in BLOCKED_BOARDS


def _from_code(code: str) -> str:
    """_from_code - a job board code as words: "acme-robotics" -> "Acme Robotics"."""
    code = re.sub(r"\.com$", "", code)
    words = [w for w in re.split(r"[-_.\s]+", code) if w]
    while len(words) > 1 and (words[-1].lower() in ("inc", "jobs", "careers", "org") or words[-1].isdigit()):
        words.pop()
    return " ".join(_SMALL_WORDS.get(w, w[0].upper() + w[1:]) for w in words)


def company(posting: dict) -> str:
    """company - a readable company name for a posting from ``sources.fetch_posting``.

    Greenhouse gives a name, often with recruiting words added; Lever and Ashby
    give only the code from the address. COMPANY_NAMES corrects what the rules can't.
    """
    found = _BOARD_CODE.search(posting.get("api_url") or "")
    given = " ".join((posting.get("company") or "").split())
    code = unquote(found.group(1)) if found else given
    if code.lower() in COMPANY_NAMES:
        return COMPANY_NAMES[code.lower()]
    if "greenhouse" not in (posting.get("api_url") or ""):
        return _from_code(code)
    name = _LEGAL.sub("", _BOARD_WORDS.sub("", given)).strip(" ,-–")
    return name or _from_code(code)


# --- one role -------------------------------------------------------------------------
def record(listing_id: str, url: str, posting: dict, checked_on: str) -> dict:
    """record - one open posting as it appears in board.json.

    Parameters:
        listing_id (str): The listing's id, stable from day to day.
        url (str): The apply link.
        posting (dict): From ``sources.fetch_posting``.
        checked_on (str): The day the posting was read, YYYY-MM-DD.

    Returns:
        dict: ``id``, ``company``, ``title``, ``category``, ``location``,
        ``places``, ``url``, ``labels``, ``class_year``, ``deadline`` (as the
        job board gives it, or None if it is not clearly a date), and
        ``checked_on``. Title, location, deadline, and quotes are the employer's.
    """
    title = " ".join((posting.get("title") or "").split())
    location = " ".join((posting.get("location") or "").split())
    deadline = posting.get("deadline")
    return {
        "id": listing_id,
        "company": company(posting),
        "title": title,
        "category": category(title),
        "location": location,
        "places": places(location),
        "url": url,
        "labels": labels(posting.get("description")),
        "class_year": class_year(posting.get("description")),
        "deadline": str(deadline) if deadline and parse_deadline(deadline) else None,
        "checked_on": checked_on,
    }
