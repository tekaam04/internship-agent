"""
test_job_boards.py - the Lever and Ashby readers and the fetch_posting dispatcher (no network).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sources  # noqa: E402

LEVER_ID = "5c4c65c5-77da-4d36-856c-4ade87631019"
ASHBY_ID = "f22cee0e-55d9-42cd-806e-1c1fc7217770"
LEVER_POSTING = {
    "text": "Software Engineer, Internship", "createdAt": 1767225600000,
    "categories": {"location": "New York, NY", "commitment": "Internship"},
    "descriptionPlain": "About us.", "description": "<p>About us.</p>",
    "lists": [{"text": "What We Require", "content": "<li>Python</li><li>US work authorization</li>"}],
    "additionalPlain": "Equal opportunity employer.",
}
ASHBY_BOARD = {"jobs": [
    {"id": ASHBY_ID, "title": "Hardware Engineering Intern", "location": "Austin, TX",
     "isListed": True, "publishedAt": "2026-05-21T21:09:03.523+00:00",
     "descriptionPlain": "Build batteries.", "descriptionHtml": "<p>Build batteries.</p>"},
    {"id": "aaaaaaaa-0000-0000-0000-000000000000", "title": "Old", "isListed": False},
]}


@pytest.fixture
def fake_api(monkeypatch):
    """Answer API URLs from a dict; a missing URL is a 404."""
    pages, asked = {}, []

    def fake(url, *, use_cache=True, cache_only=False):
        asked.append(url)
        if url not in pages:
            raise sources.SourceError(f"{url} returned HTTP 404", status=404)
        return pages[url]
    monkeypatch.setattr(sources, "http_get_json", fake)
    return pages, asked


def test_lever_posting_is_read_in_page_order(fake_api):
    pages, asked = fake_api
    pages[f"https://api.lever.co/v0/postings/palantir/{LEVER_ID}?mode=json"] = LEVER_POSTING
    job = sources.fetch_posting(f"https://jobs.lever.co/palantir/{LEVER_ID}/apply")
    assert job["title"] == "Software Engineer, Internship"
    assert job["location"] == "New York, NY" and job["deadline"] is None
    text = job["description"]
    assert text.index("About us") < text.index("What We Require") < text.index("Equal opportunity")
    assert "US work authorization" in text
    assert job["updated_at"].startswith("2026-01-01")


def test_lever_eu_uses_eu_api(fake_api):
    pages, asked = fake_api
    pages[f"https://api.eu.lever.co/v0/postings/acme/{LEVER_ID}?mode=json"] = LEVER_POSTING
    sources.lever_job(f"https://jobs.eu.lever.co/acme/{LEVER_ID}")
    assert asked == [f"https://api.eu.lever.co/v0/postings/acme/{LEVER_ID}?mode=json"]


def test_removed_lever_posting_is_closed(fake_api):
    with pytest.raises(sources.SourceError, match="closed or removed") as error:
        sources.lever_job(f"https://jobs.lever.co/palantir/{LEVER_ID}")
    assert error.value.status == 404


def test_ashby_job_found_on_board(fake_api):
    pages, _ = fake_api
    pages["https://api.ashbyhq.com/posting-api/job-board/base-power"] = ASHBY_BOARD
    job = sources.fetch_posting(f"https://jobs.ashbyhq.com/base-power/{ASHBY_ID}/application")
    assert job["title"] == "Hardware Engineering Intern"
    assert job["description"] == "Build batteries." and job["deadline"] is None


@pytest.mark.parametrize("job_id", ["aaaaaaaa-0000-0000-0000-000000000000",
                                    "99999999-9999-9999-9999-999999999999"])
def test_ashby_missing_or_unlisted_job_is_closed(fake_api, job_id):
    pages, _ = fake_api
    pages["https://api.ashbyhq.com/posting-api/job-board/base-power"] = ASHBY_BOARD
    with pytest.raises(sources.SourceError, match="closed or removed"):
        sources.ashby_job(f"https://jobs.ashbyhq.com/base-power/{job_id}")


def test_unsupported_board_is_refused_without_a_request(fake_api):
    _, asked = fake_api
    with pytest.raises(sources.SourceError, match="not supported"):
        sources.fetch_posting("https://acme.wd5.myworkdayjobs.com/en-US/careers/job/123")
    assert asked == []
