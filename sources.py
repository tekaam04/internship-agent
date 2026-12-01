"""
sources.py - read the external data sources the agent uses.

    load_simplify_snapshot(date)  # SimplifyJobs listings.json, saved on that date
    greenhouse_job(url)           # one full posting from the Greenhouse job board API

Every HTTP response is saved in data/http_cache/ keyed by URL, so reruns read
the same pages instead of calling the APIs again. The cache is committed with
the snapshot so evaluation runs see the same data.
"""
from __future__ import annotations
import gzip
import hashlib
import html
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

DATA = Path(__file__).parent / "data"
SNAPSHOTS = DATA / "snapshots"
HTTP_CACHE = DATA / "http_cache"
DEFAULT_SNAPSHOT = "2026-10-31"
SIMPLIFY_LIVE_URL = ("https://raw.githubusercontent.com/SimplifyJobs/"
                     "Summer2027-Internships/dev/.github/scripts/listings.json")
HTTP_TIMEOUT_S = 20
# Greenhouse posting URLs look like https://job-boards.greenhouse.io/<board>/jobs/<id>.
_GREENHOUSE_URL = re.compile(r"https?://(?:job-)?boards(\.eu)?\.greenhouse\.io/([^/?#]+)/jobs/(\d+)")
# Trailing words in a listing's company name that are not part of the
# Greenhouse board name ("Akuna Capital University" -> "akunacapital").
_COMPANY_SUFFIXES = {"university", "inc", "llc", "ltd", "corp", "corporation", "co",
                     "group", "technologies", "careers", "campus", "early", "talent"}


class SourceError(Exception):
    """SourceError - an external source could not be reached or read.

    Description:
        Raised with a message that names the source, so the agent can report
        which source failed and still return partial results.
    """


def http_get_json(url: str, *, use_cache: bool = True) -> object:
    """http_get_json - fetch a URL and parse its JSON body.

    Parameters:
        url (str): The URL to fetch.
        use_cache (bool): Whether to reuse a saved response for this URL.

    Returns:
        object: The parsed JSON value.

    Raises:
        SourceError: If the request fails, times out, or is not JSON.

    Description:
        Responses are saved under HTTP_CACHE as ``<sha256 of url>.json`` with
        the URL alongside the body, so a cached file can be traced back to
        where it came from.
    """
    path = HTTP_CACHE / f"{hashlib.sha256(url.encode()).hexdigest()}.json"
    if use_cache and path.exists():
        return json.loads(path.read_text())["body"]

    request = urllib.request.Request(url, headers={"User-Agent": "cis1990-internship-agent"})
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            body = json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        raise SourceError(f"{url} returned HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise SourceError(f"{url} could not be reached: {error}") from error
    except json.JSONDecodeError as error:
        raise SourceError(f"{url} did not return JSON") from error

    HTTP_CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"url": url, "body": body}))
    return body


def load_simplify_snapshot(date: str = DEFAULT_SNAPSHOT) -> list[dict]:
    """load_simplify_snapshot - read a saved SimplifyJobs listings file.

    Parameters:
        date (str): The snapshot folder name, e.g. "2026-10-31".

    Returns:
        list[dict]: Every listing record, active or not, as SimplifyJobs
        wrote it.

    Raises:
        SourceError: If no snapshot exists for that date.
    """
    path = SNAPSHOTS / date / "simplify_listings.json.gz"
    if not path.exists():
        raise SourceError(f"SimplifyJobs snapshot {path} not found")
    with gzip.open(path, "rt") as f:
        return json.load(f)


def save_simplify_snapshot(date: str) -> Path:
    """save_simplify_snapshot - download today's SimplifyJobs list and save it.

    Parameters:
        date (str): The folder name to save under, normally today's date.

    Returns:
        Path: The saved ``simplify_listings.json.gz`` file.

    Description:
        Bypasses the HTTP cache so the download is current. Evaluation uses
        a saved snapshot, never the live list, so results can be reproduced.
    """
    listings = http_get_json(SIMPLIFY_LIVE_URL, use_cache=False)
    path = SNAPSHOTS / date / "simplify_listings.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(listings, f)
    return path


def ats_of(url: str) -> str:
    """ats_of - name the applicant tracking system behind a posting URL.

    Parameters:
        url (str): An apply link.

    Returns:
        str: "greenhouse", "lever", "ashby", "workday", or "other".
    """
    # Company career sites that embed Greenhouse put the job id in gh_jid.
    if "gh_jid=" in url:
        return "greenhouse"
    for name, marker in (("greenhouse", "greenhouse.io"), ("lever", "lever.co"),
                         ("ashby", "ashbyhq.com"), ("workday", "myworkdayjobs.com")):
        if marker in url:
            return name
    return "other"


def html_to_text(raw: str) -> str:
    """html_to_text - turn a posting's HTML into plain text.

    Parameters:
        raw (str): HTML, possibly escaped twice as Greenhouse returns it.

    Returns:
        str: The text with tags removed, block tags turned into line breaks,
        and runs of spaces collapsed.
    """
    text = html.unescape(html.unescape(raw or ""))
    text = re.sub(r"<(br|/p|/li|/h\d|/div)[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def board_guesses(company: str) -> list[str]:
    """board_guesses - likely Greenhouse board names for a company.

    Parameters:
        company (str): The company name from the listing, e.g.
            "Akuna Capital University".

    Returns:
        list[str]: Candidate board names, most likely first, without
        duplicates: the whole name squashed ("akunacapitaluniversity"),
        the name without a trailing word like "University" or "Inc", and
        the first word ("akuna").

    Description:
        A company-site link such as ``optiver.com/...?gh_jid=123`` has the
        Greenhouse job id but not the board name the API needs. Boards are
        usually the company name in lowercase without spaces, so these
        guesses are tried in order.
    """
    words = re.findall(r"[a-z0-9]+", company.lower())
    trimmed = words[:-1] if len(words) > 1 and words[-1] in _COMPANY_SUFFIXES else words
    guesses = ["".join(words), "".join(trimmed), "-".join(trimmed), words[0] if words else ""]
    return [g for g in dict.fromkeys(guesses) if g]


def _greenhouse_by_gh_jid(url: str, company: str | None) -> tuple[str, str, dict]:
    """_greenhouse_by_gh_jid - fetch a posting linked from a company site.

    Parameters:
        url (str): A link containing ``gh_jid=<id>``.
        company (str | None): The listing's company name, for board guesses.

    Returns:
        tuple[str, str, dict]: The board that worked, its API URL, and the
        posting JSON.

    Raises:
        SourceError: If the link has no ``gh_jid``, no company is given, or
        no guessed board has the job.
    """
    found = re.search(r"gh_jid=(\d+)", url)
    if not found or not company:
        raise SourceError(f"not a Greenhouse posting URL: {url}")
    job_id = found.group(1)
    for board in board_guesses(company):
        api_url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}?content=true"
        try:
            return board, api_url, http_get_json(api_url)
        except SourceError:
            continue
    raise SourceError(f"could not find the Greenhouse board for {company} (job {job_id})")


def greenhouse_job(url: str, company: str | None = None) -> dict:
    """greenhouse_job - fetch the full posting behind a Greenhouse apply link.

    Parameters:
        url (str): A Greenhouse posting URL from the listings, or a company
            site link with ``gh_jid=<id>``.
        company (str | None): The listing's company name; needed only for
            ``gh_jid`` links, to guess the board (see ``board_guesses``).

    Returns:
        dict: ``title``, ``company``, ``location``, ``deadline`` (the
        posting's ``application_deadline`` or None), ``updated_at``,
        ``description`` (plain text), and ``api_url``.

    Raises:
        SourceError: If the URL is not a Greenhouse posting or the API call
        fails.
    """
    match = _GREENHOUSE_URL.match(url)
    if match:
        _eu, board, job_id = match.groups()
        # EU boards (job-boards.eu.greenhouse.io) are served by the same API
        # host; "boards-api.eu.greenhouse.io" does not exist.
        api_url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}?content=true"
        job = http_get_json(api_url)
    else:
        board, api_url, job = _greenhouse_by_gh_jid(url, company)
    if not isinstance(job, dict) or "title" not in job:
        raise SourceError(f"Greenhouse returned no posting for {board}/{api_url}")
    return {
        "title": job.get("title"),
        "company": job.get("company_name") or board,
        "location": (job.get("location") or {}).get("name"),
        "deadline": job.get("application_deadline"),
        "updated_at": job.get("updated_at"),
        "description": html_to_text(job.get("content", "")),
        "api_url": api_url,
    }
