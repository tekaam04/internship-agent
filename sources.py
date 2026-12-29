"""
sources.py - read the external data sources the agent uses.

    load_simplify_snapshot(date)  # SimplifyJobs listings.json, saved on that date
    fetch_posting(url, company)   # one full posting from Greenhouse, Lever, or Ashby

Every HTTP response is saved in data/http_cache/ keyed by URL. A saved copy
is reused for ``HTTP_CACHE_MAX_AGE_H`` hours (default 24), then fetched again,
so a closed role or a changed deadline shows up within a day. If the fetch
fails because the site can't be reached, the old copy is used instead.
"""
from __future__ import annotations
import gzip
import hashlib
import html
import http.client
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

DATA = Path(__file__).parent / "data"
SNAPSHOTS = DATA / "snapshots"
HTTP_CACHE = DATA / "http_cache"


def latest_snapshot() -> str:
    """latest_snapshot - the newest saved SimplifyJobs download, e.g. "2026-12-19".

    Returns:
        str: The newest snapshot folder name, or "2026-10-31" (the copy kept
        in git) if none is found.
    """
    folders = sorted(p.parent.name for p in SNAPSHOTS.glob("*/simplify_listings.json.gz"))
    return folders[-1] if folders else "2026-10-31"


DEFAULT_SNAPSHOT = latest_snapshot()
# Hours a saved HTTP response is reused before it is fetched again.
CACHE_MAX_AGE_H = float(os.environ.get("HTTP_CACHE_MAX_AGE_H", "24"))
SIMPLIFY_LIVE_URL = ("https://raw.githubusercontent.com/SimplifyJobs/"
                     "Summer2027-Internships/dev/.github/scripts/listings.json")
HTTP_TIMEOUT_S = 20
# Answers that mean "try again later", not that the posting changed. The daily
# scan reads over a thousand postings, enough for Greenhouse to answer 429.
_TRY_LATER = (429, 500, 502, 503, 504)
_RETRY_WAITS_S = (3, 10, 25)
# Greenhouse posting URLs look like https://job-boards.greenhouse.io/<board>/jobs/<id>.
_GREENHOUSE_URL = re.compile(r"https?://(?:job-)?boards(\.eu)?\.greenhouse\.io/([^/?#]+)/jobs/(\d+)")
# Lever: https://jobs.lever.co/<company>/<uuid>[/apply]; EU boards use jobs.eu.lever.co.
_LEVER_URL = re.compile(r"https?://jobs\.(eu\.)?lever\.co/([^/?#]+)/([0-9a-f-]{36})")
# Ashby: https://jobs.ashbyhq.com/<board>/<uuid>[/application]
_ASHBY_URL = re.compile(r"https?://jobs\.ashbyhq\.com/([^/?#]+)/([0-9a-f-]{36})")
# Job boards whose full postings can be read.
READABLE_ATS = ("greenhouse", "lever", "ashby")
# Trailing words in a listing's company name that are not part of the
# Greenhouse board name ("Akuna Capital University" -> "akunacapital").
_COMPANY_SUFFIXES = {"university", "inc", "llc", "ltd", "corp", "corporation", "co",
                     "group", "technologies", "careers", "campus", "early", "talent"}


class SourceError(Exception):
    """SourceError - an external source could not be reached or read.

    Description:
        Raised with a message that names the source, so the agent can report
        which source failed and still return partial results. ``status`` is
        the HTTP status code when the server answered with an error.
    """

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def http_get_json(url: str, *, use_cache: bool = True, cache_only: bool = False) -> object:
    """http_get_json - fetch a URL and parse its JSON body.

    Parameters:
        url (str): The URL to fetch.
        use_cache (bool): Whether to reuse a saved response for this URL.
        cache_only (bool): Return the saved copy whatever its age, and never
            make a request (raises SourceError if there is none).

    Returns:
        object: The parsed JSON value.

    Raises:
        SourceError: If the request fails, times out, or is not JSON, and
        there is no saved copy to fall back on. An HTTP error about the
        posting (such as 404 for a removed one) is always raised, never
        covered by a saved copy; "try again later" errors (``_TRY_LATER``) are.

    Description:
        Responses are saved under HTTP_CACHE as ``<sha256 of url>.json`` with
        the URL alongside the body, so a cached file can be traced back to
        where it came from. A copy younger than ``CACHE_MAX_AGE_H`` hours is
        returned without a request.
    """
    path = HTTP_CACHE / f"{hashlib.sha256(url.encode()).hexdigest()}.json"
    if cache_only:
        saved = _read_saved(path)
        if saved is None:
            raise SourceError(f"{url} is not saved")
        return saved["body"]
    saved = _read_saved(path) if use_cache else None
    if saved is not None:
        age_h = (time.time() - path.stat().st_mtime) / 3600
        if age_h < CACHE_MAX_AGE_H:
            return saved["body"]
    try:
        return _fetch_and_save(url, path)
    except SourceError as error:
        # The site answered (e.g. 404: the posting was removed): that is news,
        # not an outage, so the old copy must not hide it.
        if error.status in (None, *_TRY_LATER) and saved is not None:
            print(f"Note: using a saved copy of {url}; the site could not be reached ({error}).")
            return saved["body"]
        raise


def _read_saved(path: Path) -> dict | None:
    """_read_saved - a saved response (``url`` and ``body``), or None if missing or unreadable."""
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):   # missing, or cut short by an interrupted write
        return None
    return saved if isinstance(saved, dict) and "body" in saved else None


def saved_on(url: str) -> date | None:
    """saved_on - the day the saved copy of a URL was downloaded, or None if there is none.

    ``http_get_json`` falls back on an old copy when a site can't be reached, so
    this can be earlier than the day of the scan.
    """
    try:
        return date.fromtimestamp((HTTP_CACHE / f"{hashlib.sha256(url.encode()).hexdigest()}.json").stat().st_mtime)
    except OSError:
        return None


def _write_saved(path: Path, url: str, body: object) -> None:
    """_write_saved - save a response in one step.

    The scan's threads can save and read the same Ashby board at once, so the
    file is written under a temporary name and then renamed: a reader sees the
    old copy or the new one, never half of one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as f:
            json.dump({"url": url, "body": body}, f)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _fetch_and_save(url: str, path: Path | None, *, retry_unreachable: bool = False) -> object:
    """_fetch_and_save - request a URL, save the JSON body at ``path`` (if given), and return it.

    A "try again later" answer is retried after each of ``_RETRY_WAITS_S``.
    With ``retry_unreachable``, so is no usable answer at all: a timeout, a
    dropped connection, or a body cut short.
    """
    retried = (None, *_TRY_LATER) if retry_unreachable else _TRY_LATER
    for wait in (*_RETRY_WAITS_S, None):
        try:
            body = _request_json(url)
            break
        except SourceError as error:
            if error.status not in retried or wait is None:
                raise
            if retry_unreachable:
                print(f"Note: {error}. Trying again in {wait} s.")
            time.sleep(wait)
    if path is not None:
        _write_saved(path, url, body)
    return body


def _request_json(url: str) -> object:
    """_request_json - one request for a URL, parsed as JSON; SourceError if it fails."""
    request = urllib.request.Request(url, headers={"User-Agent": "cis1990-internship-agent"})
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        raise SourceError(f"{url} returned HTTP {error.code}", status=error.code) from error
    except (OSError, http.client.HTTPException) as error:
        # OSError covers URLError, timeouts, and a connection dropped while the
        # answer is being read, which urllib does not wrap in URLError.
        raise SourceError(f"{url} could not be reached: {error}") from error
    except ValueError as error:   # not JSON, or not text
        raise SourceError(f"{url} did not return JSON") from error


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


def save_simplify_snapshot(date: str, *, retry_unreachable: bool = False) -> Path:
    """save_simplify_snapshot - download today's SimplifyJobs list and save it.

    Parameters:
        date (str): The folder name to save under, normally today's date.
        retry_unreachable (bool): Also retry when the site times out or drops
            the connection (see ``_fetch_and_save``).

    Returns:
        Path: The saved ``simplify_listings.json.gz`` file.

    Description:
        Bypasses the HTTP cache so the download is current, and doesn't save
        the large list there (the snapshot folder already keeps it).
    """
    listings = _fetch_and_save(SIMPLIFY_LIVE_URL, None, retry_unreachable=retry_unreachable)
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


def _greenhouse_by_gh_jid(url: str, company: str | None,
                          cache_only: bool = False) -> tuple[str, str, dict]:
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
            return board, api_url, http_get_json(api_url, cache_only=cache_only)
        except SourceError:
            continue
    raise SourceError(f"could not find the Greenhouse board for {company} (job {job_id})")


def greenhouse_job(url: str, company: str | None = None, cache_only: bool = False) -> dict:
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
        job = _get_posting_json(api_url, f"{board} job {job_id}", cache_only)
    else:
        board, api_url, job = _greenhouse_by_gh_jid(url, company, cache_only)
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


def _get_posting_json(api_url: str, label: str, cache_only: bool = False) -> object:
    """_get_posting_json - fetch a posting's JSON, turning 404/410 into "closed or removed".

    Parameters:
        api_url (str): The job board API URL.
        label (str): How to name the posting in an error, e.g. "acme job 12".
        cache_only (bool): See ``http_get_json``.

    Returns:
        object: The parsed JSON.

    Raises:
        SourceError: With status 404 and "posting closed or removed" when the
        board says the posting is gone; otherwise as ``http_get_json``.
    """
    try:
        return http_get_json(api_url, cache_only=cache_only)
    except SourceError as error:
        if error.status in (404, 410):
            raise SourceError(f"posting closed or removed: {label} (HTTP {error.status})",
                              status=404) from error
        raise


def lever_job(url: str, cache_only: bool = False) -> dict:
    """lever_job - fetch the full posting behind a Lever apply link.

    Parameters:
        url (str): A ``jobs.lever.co/<company>/<id>`` link (``/apply`` is fine).
        cache_only (bool): See ``http_get_json``.

    Returns:
        dict: The same fields as ``greenhouse_job``. ``deadline`` is always
        None: Lever postings have no deadline field (a deadline written in the
        text is still in ``description``).

    Raises:
        SourceError: If the URL is not a Lever posting, the posting was
        removed, or the API call fails.
    """
    match = _LEVER_URL.match(url)
    if not match:
        raise SourceError(f"not a Lever posting URL: {url}")
    eu, company, job_id = match.groups()
    api_url = f"https://api.{eu or ''}lever.co/v0/postings/{company}/{job_id}?mode=json"
    job = _get_posting_json(api_url, f"{company} job {job_id}", cache_only)
    if not isinstance(job, dict) or "text" not in job:
        raise SourceError(f"Lever returned no posting for {company}/{job_id}")
    # Lever splits a posting into an opening, titled lists (responsibilities,
    # requirements), and a closing; join them in page order.
    parts = [job.get("descriptionPlain") or html_to_text(job.get("description", ""))]
    for section in job.get("lists") or []:
        items = html_to_text(section.get("content", ""))
        parts.append(f"{section.get('text', '')}\n{items}".strip())
    parts.append(job.get("additionalPlain") or html_to_text(job.get("additional", "")))
    categories = job.get("categories") or {}
    created = job.get("createdAt")
    return {
        "title": job.get("text"),
        "company": company,
        "location": categories.get("location"),
        "deadline": None,
        "updated_at": (datetime.fromtimestamp(created / 1000, timezone.utc).isoformat()
                       if isinstance(created, (int, float)) else None),
        "description": "\n".join(p for p in parts if p).strip(),
        "api_url": api_url,
    }


def ashby_job(url: str, cache_only: bool = False) -> dict:
    """ashby_job - fetch the full posting behind an Ashby apply link.

    Parameters:
        url (str): A ``jobs.ashbyhq.com/<board>/<id>`` link (``/application`` is fine).
        cache_only (bool): See ``http_get_json``.

    Returns:
        dict: The same fields as ``greenhouse_job``. ``deadline`` is always
        None: Ashby postings have no deadline field.

    Raises:
        SourceError: If the URL is not an Ashby posting, the job is no longer
        on the company's board (closed), or the API call fails.

    Description:
        Ashby's public API serves a company's whole board, not one job, so the
        board is fetched (and saved, so other jobs at that company are free)
        and the job is found in it by id.
    """
    match = _ASHBY_URL.match(url)
    if not match:
        raise SourceError(f"not an Ashby posting URL: {url}")
    board, job_id = match.groups()
    api_url = f"https://api.ashbyhq.com/posting-api/job-board/{board}"
    data = _get_posting_json(api_url, f"{board} job board", cache_only)
    jobs = data.get("jobs") if isinstance(data, dict) else None
    if jobs is None:
        raise SourceError(f"Ashby returned no job board for {board}")
    job = next((j for j in jobs if j.get("id") == job_id), None)
    if job is None or job.get("isListed") is False:
        raise SourceError(f"posting closed or removed: {board} job {job_id} "
                          "(no longer on the company's Ashby board)", status=404)
    return {
        "title": job.get("title"),
        "company": board,
        "location": job.get("location"),
        "deadline": None,
        "updated_at": job.get("publishedAt"),
        "description": job.get("descriptionPlain") or html_to_text(job.get("descriptionHtml", "")),
        "api_url": api_url,
    }


def fetch_posting(url: str, company: str | None = None, ats: str | None = None,
                  cache_only: bool = False) -> dict:
    """fetch_posting - fetch a full posting from whichever job board serves it.

    Parameters:
        url (str): The listing's apply link.
        company (str | None): The listing's company (Greenhouse ``gh_jid`` links need it).
        ats (str | None): The board name from ``ats_of``; worked out from the URL if None.
        cache_only (bool): Read saved copies only, never the network.

    Returns:
        dict: ``title``, ``company``, ``location``, ``deadline``,
        ``updated_at``, ``description`` (plain text), and ``api_url``.

    Raises:
        SourceError: If the board is not one of ``READABLE_ATS``, the posting
        was removed, or the fetch fails.
    """
    ats = ats or ats_of(url)
    if ats == "greenhouse":
        return greenhouse_job(url, company, cache_only)
    if ats == "lever":
        return lever_job(url, cache_only)
    if ats == "ashby":
        return ashby_job(url, cache_only)
    raise SourceError(f"full posting not available: {ats} job boards are not supported")
