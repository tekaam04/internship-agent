"""Tests for reading deadlines and the closing-soon list (temporary database, no model, no network)."""
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import applications  # noqa: E402
import db  # noqa: E402
import sources  # noqa: E402
from deadlines import closing_soon, has_passed, label, parse_deadline  # noqa: E402
from test_applications import _call, listings_db, server  # noqa: E402,F401
from test_search_fixes import PROFILE, _row  # noqa: E402

EST = timezone(timedelta(hours=-5))
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=EST)


@pytest.mark.parametrize("text, expected", [
    ("2027-02-11T01:23:34-05:00", datetime(2027, 2, 11, 1, 23, 34, tzinfo=EST)),   # as stored
    ("2027-01-08T20:00:00Z", datetime(2027, 1, 8, 20, 0, tzinfo=timezone.utc)),
    ("2027-01-15", date(2027, 1, 15)),
    ("January 15, 2027", date(2027, 1, 15)),
    ("15 Jan 2027", date(2027, 1, 15)),
])
def test_dates_are_read(text, expected):
    assert parse_deadline(text) == expected


@pytest.mark.parametrize("text", [None, "", "none listed", "not checked", "rolling", "ASAP", "January 15",
                                  "January 2027", "1/2/2027", "2027-13-40", "2027-02-30T10:00:00-05:00",
                                  "Jan 5, 2027 or until filled", "2027", "20270115"])
def test_anything_else_is_no_date(text):
    assert parse_deadline(text) is None


def test_label():
    assert label(datetime(2026, 12, 28, 18, 0, tzinfo=EST)) == "Dec 28, 2026, 6:00 PM (UTC-05:00)"
    assert label(date(2027, 1, 5)) == "Jan 5, 2027"


def test_has_passed_uses_the_time():
    assert has_passed(datetime(2026, 12, 21, 0, 0, tzinfo=EST), NOW)
    assert not has_passed(datetime(2026, 12, 21, 23, 0, tzinfo=EST), NOW)
    assert not has_passed(date(2026, 12, 21), NOW) and has_passed(date(2026, 12, 19), NOW)


@pytest.fixture
def closing_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "agent.db")
    facts = {   # id: (deadline, scan status, eligibility sentence)
        "later": ("2027-01-02T18:00:00-05:00", "ok", ""),
        "sooner": ("2026-12-24T18:00:00-05:00", "ok", ""),
        "saved": ("2027-01-03T18:00:00-05:00", "ok", "We do not offer visa sponsorship."),
        "refuses": ("2026-12-23T18:00:00-05:00", "ok", "We do not offer visa sponsorship."),
        "applied": ("2026-12-23T18:00:00-05:00", "ok", ""),
        "nope": ("2026-12-23T18:00:00-05:00", "ok", ""),
        "past": ("2026-12-21T00:00:00-05:00", "ok", ""),
        "far": ("2027-01-20T18:00:00-05:00", "ok", ""),
        "vague": ("rolling", "ok", ""),
        "closed": ("2026-12-23T18:00:00-05:00", "closed", ""),
        "inactive": ("2026-12-23T18:00:00-05:00", "ok", ""),
        "none": (None, "ok", "")}
    with db.connect() as conn:
        for name, (deadline, status, sentence) in facts.items():
            row = _row(name, name.title(), "Software Intern", ["NYC"])
            if name == "inactive":
                row = row[:11] + (0,) + row[12:]
            conn.execute("INSERT INTO listings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", row)
            conn.execute("INSERT INTO posting_facts VALUES (?, '2026-12-21', ?, ?, ?, NULL)",
                         (name, status, json.dumps([sentence] if sentence else []), deadline))
    applications.set_status("saved", "saved")
    applications.set_status("applied", "applied")
    applications.set_status("nope", "not_interested")


def test_closing_soon_saved_first_then_soonest(closing_db):
    roles = closing_soon(PROFILE, now=NOW)
    assert [r["listing_id"] for r in roles] == ["saved", "sooner", "later"]
    assert roles[1]["deadline_label"] == "Dec 24, 2026, 6:00 PM (UTC-05:00)"
    assert roles[1]["days_left"] == 3 and roles[1]["application"] is None
    assert roles[0]["application"]["status"] == "saved"


def test_closing_soon_with_nothing_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "agent.db")
    assert closing_soon(PROFILE) == []


def test_web_closing_and_deadline_labels(server, monkeypatch, tmp_path):
    import run_agent
    profile = tmp_path / "me.json"
    template = json.loads((Path(__file__).resolve().parent.parent / "profiles/template.json").read_text())
    profile.write_text(json.dumps({**template, **PROFILE}))
    monkeypatch.setattr(run_agent, "DEFAULT_PROFILE", profile)
    soon = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat(timespec="seconds")
    with db.connect() as conn:
        conn.execute("UPDATE posting_facts SET deadline = ? WHERE listing_id = 'sponsors'", (soon,))
    status, data = _call(server + "/api/closing")
    assert status == 200 and [r["listing_id"] for r in data["roles"]] == ["sponsors"]
    _call(server + "/api/status", {"listing_id": "sponsors", "status": "saved"})
    assert _call(server + "/api/applications")[1][0]["deadline_label"] == data["roles"][0]["deadline_label"]
    monkeypatch.setattr(run_agent, "DEFAULT_PROFILE", tmp_path / "missing.json")
    assert _call(server + "/api/closing")[0] == 400


# --- "try again later" answers during the scan ----------------------------------
URL = "https://boards-api.greenhouse.io/v1/boards/acme/jobs/1?content=true"


@pytest.fixture
def busy_site(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "HTTP_CACHE", tmp_path)
    monkeypatch.setattr(sources, "CACHE_MAX_AGE_H", 0)
    waits, answers = [], []
    monkeypatch.setattr(sources.time, "sleep", waits.append)

    def request(url):
        answer = answers.pop(0) if answers else 429
        if isinstance(answer, int):
            raise sources.SourceError(f"HTTP {answer}", status=answer)
        return answer
    monkeypatch.setattr(sources, "_request_json", request)
    return waits, answers


def test_rate_limit_is_retried(busy_site):
    waits, answers = busy_site
    answers += [429, {"title": "new"}]
    assert sources.http_get_json(URL) == {"title": "new"}
    assert len(waits) == 1


def test_rate_limit_falls_back_to_the_saved_copy(busy_site):
    waits, answers = busy_site
    answers += [{"title": "old"}]
    sources.http_get_json(URL)
    assert sources.http_get_json(URL) == {"title": "old"}
    assert len(waits) == len(sources._RETRY_WAITS_S)


def test_removed_posting_is_not_retried(busy_site):
    waits, answers = busy_site
    answers += [{"title": "old"}, 404]
    sources.http_get_json(URL)
    with pytest.raises(sources.SourceError):
        sources.http_get_json(URL)
    assert waits == []
