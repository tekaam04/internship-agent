"""
test_publish.py - building the public board's data file, and its page (no network, no model).
"""
import json
import os
import re
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import board  # noqa: E402
import db  # noqa: E402
import publish  # noqa: E402
import sources  # noqa: E402

PAGE = (ROOT / "site" / "index.html").read_text()
TODAY = "2026-12-29"
NOW = datetime(2026, 12, 29, 13, 0, tzinfo=timezone.utc)


def _row(name, status="ok", checked_on=TODAY):
    return {"id": name, "company": name, "url": f"https://jobs.lever.co/{name}/1", "ats": "lever",
            "status": status, "checked_on": checked_on}


def _role(name="a", checked_on=TODAY, labeled=False, **changed):
    return {"id": name, "company": "Acme", "title": "Intern", "url": "https://jobs.lever.co/a/1",
            "labels": [{"label": "unclear", "quote": "q"}] if labeled else [], "checked_on": checked_on, **changed}


def _board(roles, read_today=None):
    return {"roles": roles, "counts": {"read_today": len(roles) if read_today is None else read_today}}


@pytest.fixture
def postings(monkeypatch):
    """Saved postings: every one says it does not sponsor. ``copied`` sets when one was downloaded."""
    copied = {}

    def fetch(url, company, ats, cache_only=False):
        assert cache_only, "publish.py must not fetch a posting twice"
        if company == "odd":
            raise KeyError("location")
        return {"title": "Software Intern", "company": company, "location": "Remote", "deadline": None,
                "description": "We do not offer visa sponsorship.", "api_url": company}
    monkeypatch.setattr(sources, "fetch_posting", fetch)
    monkeypatch.setattr(sources, "saved_on", lambda name: copied.get(name, date.fromisoformat(TODAY)))
    return copied


# --- building -------------------------------------------------------------------------
def test_first_run_has_no_previous_board(postings):
    new, seen = publish.build([_row("a"), _row("b", "closed"), _row("c", "error")], None, NOW)
    assert [r["id"] for r in new["roles"]] == ["a"]
    assert new["generated_at"] == "2026-12-29T13:00:00Z"
    assert new["counts"] == {"open": 1, "read_today": 1, "carried_over": 0, "errors": 1}
    assert seen["closed"] == 1


@pytest.mark.parametrize("checked_on, kept", [
    ("2026-12-28", True), ("2026-12-26", True), ("2026-12-25", False)])
def test_a_posting_that_fails_keeps_its_record_for_three_days(postings, checked_on, kept):
    old = _role("a", checked_on, title="As it was")
    new, _ = publish.build([_row("a", "error")], _board([old]), NOW)
    assert new["roles"] == ([old] if kept else [])   # the older date is kept too
    assert new["counts"]["carried_over"] == int(kept) and new["counts"]["errors"] == 1


def test_closed_and_delisted_roles_are_not_carried_over(postings):
    previous = _board([_role("closed"), _role("gone from the list")])
    new, _ = publish.build([_row("closed", "closed")], previous, NOW)
    assert new["roles"] == []


def test_one_odd_posting_is_carried_over_and_does_not_stop_the_rest(postings):
    new, _ = publish.build([_row("odd"), _row("a")], _board([_role("odd", "2026-12-28")]), NOW)
    assert {r["id"]: r["checked_on"] for r in new["roles"]} == {"odd": "2026-12-28", "a": TODAY}


def test_a_blocked_job_board_is_left_out_and_not_carried_over(postings, monkeypatch):
    fetch = sources.fetch_posting
    api = "https://api.lever.co/v0/postings/{}/1?mode=json"
    monkeypatch.setattr(sources, "fetch_posting", lambda url, company, ats, cache_only=False: {
        **fetch(url, company, ats, cache_only), "api_url": api.format("salesdemo-jr" if company == "demo" else company)})
    monkeypatch.setattr(sources, "saved_on", lambda url: date.fromisoformat(TODAY))
    new, seen = publish.build([_row("demo"), _row("a")], _board([_role("demo", "2026-12-28")]), NOW)
    assert [r["id"] for r in new["roles"]] == ["a"]
    assert seen["blocked"] == 1 and new["counts"]["errors"] == 0


def test_a_role_read_from_an_old_copy_shows_the_copys_date(postings):
    """When a site is down the scan uses an older saved copy and still says "ok"."""
    postings.update({"yesterday": date(2026, 12, 28), "old": date(2026, 12, 26), "too old": date(2026, 12, 25)})
    new, _ = publish.build([_row("yesterday"), _row("old"), _row("too old")], None, NOW)
    assert {r["id"]: r["checked_on"] for r in new["roles"]} == {"yesterday": "2026-12-28", "old": "2026-12-26"}
    assert new["counts"] == {"open": 2, "read_today": 1, "carried_over": 1, "errors": 2}


def test_a_reused_scan_does_not_look_newer_than_it_is(postings):
    long_ago = "2026-11-01"
    postings["a"] = date(2026, 11, 5)   # fetched again after the scan
    new, _ = publish.build([_row("a", checked_on=long_ago)], None)
    made = datetime.fromisoformat(new["generated_at"].replace("Z", "+00:00"))
    assert made.astimezone().date() == date.fromisoformat(long_ago)
    assert new["roles"][0]["checked_on"] == long_ago


# --- the checks -----------------------------------------------------------------------
def test_too_few_postings_blocks_and_force_skips_it():
    previous = _board([_role(str(n)) for n in range(100)])
    assert publish.problems(_board([_role()], 80), previous) == []
    assert "only 79 postings" in publish.problems(_board([_role()], 79), previous)[0]
    assert publish.problems(_board([_role()], 79), previous, force=True) == []


def test_first_run_needs_900_postings():
    assert publish.problems(_board([_role()], 900), None) == []
    assert len(publish.problems(_board([_role()], 899), None)) == 1
    assert publish.problems(_board([_role()], 899), None, force=True) == []


def test_losing_half_the_labels_blocks_and_force_skips_it():
    previous = _board([_role(labeled=n < 4) for n in range(10)])
    assert publish.problems(_board([_role(labeled=n < 2) for n in range(10)]), previous) == []
    fewer = _board([_role(labeled=n < 1) for n in range(10)])
    assert "have a label" in publish.problems(fewer, previous)[0]
    assert publish.problems(fewer, previous, force=True) == []


@pytest.mark.parametrize("changed", [
    {"id": ""}, {"company": " "}, {"title": None}, {"url": None}, {"url": "javascript:alert(1)"},
    {"url": "https://"}, {"url": "//acme.co/job"}])
def test_an_invalid_role_blocks_even_with_force(changed):
    new = _board([_role(**changed)], 900)
    assert len(publish.problems(new, None)) == 1
    assert len(publish.problems(new, None, force=True)) == 1


# --- the command ----------------------------------------------------------------------
@pytest.fixture
def project(tmp_path, monkeypatch, postings):
    """An empty project with a saved scan of 10 postings; any download fails the test."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "agent.db")
    monkeypatch.setattr(publish, "BOARD_PATH", tmp_path / "site" / "board.json")
    monkeypatch.setattr(publish, "FIRST_RUN_MINIMUM", 5)
    for name in ("save_simplify_snapshot", "_request_json"):
        monkeypatch.setattr(sources, name, lambda *a, **k: pytest.fail("nothing may be downloaded"))
    with db.connect() as conn:
        for n in range(10):
            conn.execute("INSERT INTO listings (id, company, title, url, ats, active) VALUES (?, ?, 'x', ?, 'lever', 1)",
                         (str(n), f"co-{n}", f"https://jobs.lever.co/co-{n}/1"))
            conn.execute("INSERT INTO posting_facts VALUES (?, ?, 'ok', '[]', NULL, NULL)", (str(n), TODAY))
    return publish.BOARD_PATH


def _result(capsys):
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_dry_run_writes_the_board_and_one_result_line(project, capsys):
    assert publish.main(["--dry-run", "--reuse-scan"]) == 0
    assert len(json.loads(project.read_text())["roles"]) == 10
    result = _result(capsys)
    assert (result["result"], result["open"], result["read_today"]) == ("published", 10, 10)
    assert [p.name for p in project.parent.iterdir()] == ["board.json"]   # no temporary file left


def test_a_blocked_board_leaves_the_previous_one(project, capsys):
    project.parent.mkdir()
    before = json.dumps(_board([_role(f"old{n}") for n in range(50)]))
    project.write_text(before)
    assert publish.main(["--dry-run", "--reuse-scan"]) == 1
    assert project.read_text() == before and _result(capsys)["result"] == "blocked"
    assert publish.main(["--dry-run", "--reuse-scan", "--force"]) == 0
    assert project.read_text() != before


def test_a_failed_download_or_scan_is_not_hidden(project, monkeypatch, capsys):
    def unreachable(*args, **kwargs):
        raise sources.SourceError("the list could not be reached")
    monkeypatch.setattr(sources, "save_simplify_snapshot", unreachable)
    assert publish.main(["--dry-run"]) == 1
    assert _result(capsys)["result"] == "failed" and not project.exists()

    monkeypatch.setattr(sources, "save_simplify_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(db, "load_listings", lambda *a: 10)

    def broken():
        raise RuntimeError("scan broke")
    monkeypatch.setattr(publish.scan, "scan", broken)
    with pytest.raises(RuntimeError, match="scan broke"):
        publish.main(["--dry-run"])
    assert not project.exists()


def test_a_damaged_previous_board_is_reported(project, capsys):
    project.parent.mkdir()
    project.write_text('{"roles": [')
    assert publish.main(["--dry-run", "--reuse-scan"]) == 1
    assert "damaged" in _result(capsys)["problems"][0]


def test_publishing_for_real_is_not_built_yet(project, capsys):
    assert publish.main([]) == 2
    assert "not built yet" in capsys.readouterr().err and not project.exists()


def test_dry_run_needs_no_key_or_profile_and_loads_no_model(tmp_path):
    """In a folder holding only the code: no .env, profiles/, or data/."""
    for file in ROOT.glob("*.py"):
        (tmp_path / file.name).write_text(file.read_text())
    code = ("import sys, publish; status = publish.main(['--dry-run', '--reuse-scan']); "
            "print(status, sorted(m for m in ('google.genai', 'retrieval', 'refresh', 'boto3') if m in sys.modules))")
    env = {key: value for key, value in os.environ.items() if key != "GEMINI_API_KEY"}
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    lines = done.stdout.strip().splitlines()
    assert "no scan is saved" in json.loads(lines[0])["problems"][0], done.stderr
    assert lines[1] == "1 []"


# --- the page -------------------------------------------------------------------------
def test_the_page_only_adds_posting_text_as_text():
    script = PAGE.split("<script>")[1]
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|createContextualFragment|"
                         r"DOMParser|srcdoc|\beval\b|new Function", script)
    assert 'url.protocol === "https:" || url.protocol === "http:"' in script


def test_the_page_loads_nothing_from_other_sites_and_is_not_indexed():
    assert not re.search(r"<(?:script|img|iframe|link)\b[^>]*(?:src|href)=|@import|url\(", PAGE)
    assert '<meta name="robots" content="noindex">' in PAGE


def test_the_pages_labels_match_the_rules():
    shown = dict(re.findall(r'^  (\w+): \["([^"]+)", "\w+"\],$', PAGE, re.M))
    assert shown == board.LABELS and list(shown) == list(board.LABELS)


def test_the_role_count_is_a_heading_and_is_announced():
    assert '<h2 class="count" id="count">' in PAGE   # role="status" on it would hide the heading
    assert re.search(r'id="announce" role="status"', PAGE)


def test_the_sites_name_is_written_once():
    name = re.search(r"<title>(.+)</title>", PAGE).group(1)
    assert PAGE.count(name) == 1
