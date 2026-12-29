"""
test_publish.py - building the public board's data file, and its page (no network, no model).
"""
import io
import json
import os
import re
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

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


# --- publishing to S3 -----------------------------------------------------------------
class FakeS3:
    """An S3 bucket in memory. ``fail`` maps a method name to the error it raises."""

    def __init__(self, files=None, fail=None):
        self.files, self.fail, self.puts = dict(files or {}), fail or {}, []

    def _start(self, method, bucket):
        assert bucket == "a-bucket"
        if method in self.fail:
            raise self.fail[method]

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys):
        self._start("list_objects_v2", Bucket)
        assert Prefix == "board.json"   # the only name the job may list
        return {"Contents": [{"Key": key} for key in sorted(self.files) if key.startswith(Prefix)][:MaxKeys]}

    def get_object(self, *, Bucket, Key):
        self._start("get_object", Bucket)
        return {"Body": io.BytesIO(self.files[Key])}

    def put_object(self, *, Bucket, Key, Body, **headers):
        self._start(f"put {Key.split('/')[0]}", Bucket)
        self.files[Key] = Body
        self.puts.append((Key, headers))


ACCOUNT = "123456789012"


def _refused(code):
    return ClientError({"Error": {"Code": code, "Message": f"arn:aws:sts::{ACCOUNT}:assumed-role/job may not"}}, "Get")


@pytest.fixture
def s3(project, monkeypatch):
    """The project, set up to publish to a fake bucket. The download and scan are skipped."""
    fake = FakeS3()
    monkeypatch.setenv("BOARD_BUCKET", "a-bucket")
    monkeypatch.setattr(boto3, "client", lambda *a, **k: fake)
    monkeypatch.setattr(sources, "save_simplify_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(db, "load_listings", lambda *a: 10)
    monkeypatch.setattr(publish.scan, "scan", lambda: None)
    return fake


def test_first_publish_saves_the_days_copy_then_the_board(s3, project, capsys):
    assert publish.main([]) == 0
    assert [key for key, _ in s3.puts] == [f"history/{TODAY}.json", "board.json"]
    assert s3.files["board.json"] == s3.files[f"history/{TODAY}.json"]
    assert len(json.loads(s3.files["board.json"])["roles"]) == 10
    assert all(headers["ContentType"] == "application/json" for _, headers in s3.puts)
    assert s3.puts[1][1]["CacheControl"] == "public, max-age=300"
    lines = capsys.readouterr().out.strip().splitlines()
    result = json.loads(lines[0])
    assert len(lines) == 1 and (result["result"], result["date"], result["open"]) == ("published", TODAY, 10)
    assert "seconds" in result and not project.exists()


def test_the_board_in_s3_is_the_one_compared_and_carried_over(s3, capsys):
    s3.files["board.json"] = json.dumps(_board([_role(f"old{n}") for n in range(50)])).encode()
    before = dict(s3.files)
    assert publish.main([]) == 1
    assert _result(capsys)["result"] == "blocked" and s3.files == before
    assert publish.main(["--force"]) == 0

    with db.connect() as conn:
        conn.execute("UPDATE posting_facts SET status = 'error' WHERE listing_id = '3'")
    assert publish.main([]) == 0
    assert _result(capsys)["carried_over"] == 1


@pytest.mark.parametrize("method", ["list_objects_v2", "get_object"])
@pytest.mark.parametrize("error, shown", [
    (_refused("AccessDenied"), "AccessDenied"), (_refused("NoSuchBucket"), "NoSuchBucket"),
    (_refused("NoSuchKey"), "NoSuchKey"), (EndpointConnectionError(endpoint_url="https://x"), "EndpointConnectionError")])
def test_an_s3_error_is_not_a_first_run(s3, monkeypatch, capsys, method, error, shown):
    s3.files["board.json"] = json.dumps(_board([_role()])).encode()
    s3.fail[method] = error
    monkeypatch.setattr(sources, "save_simplify_snapshot", lambda *a, **k: pytest.fail("it must stop first"))
    assert publish.main([]) == 1
    printed = capsys.readouterr()
    assert shown in json.loads(printed.out)["problems"][0] and not s3.puts
    assert ACCOUNT not in printed.out + printed.err


def test_a_damaged_board_in_s3_stops_the_job(s3, capsys):
    s3.files["board.json"] = b'{"roles": ['
    assert publish.main([]) == 1
    assert "damaged" in _result(capsys)["problems"][0] and not s3.puts


@pytest.mark.parametrize("step", ["put history", "put board.json"])
def test_a_failed_upload_leaves_the_old_board_and_is_reported(s3, capsys, step):
    old = json.dumps(_board([_role(str(n)) for n in range(10)])).encode()
    s3.files["board.json"] = old
    s3.fail[step] = _refused("AccessDenied")
    assert publish.main([]) == 1
    assert s3.files["board.json"] == old and _result(capsys)["result"] == "failed"


def test_a_dry_run_never_contacts_aws(s3, project, monkeypatch):
    monkeypatch.setattr(boto3, "client", lambda *a, **k: pytest.fail("a dry run must not contact AWS"))
    assert publish.main(["--dry-run"]) == 0
    assert project.exists()


@pytest.mark.parametrize("arguments, bucket", [([], ""), (["--reuse-scan"], "a-bucket")])
def test_publishing_needs_a_bucket_and_a_fresh_scan(project, monkeypatch, arguments, bucket):
    monkeypatch.setenv("BOARD_BUCKET", bucket)
    with pytest.raises(SystemExit) as stopped:
        publish.main(arguments)
    assert stopped.value.code == 2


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


def test_the_image_gets_only_the_code_the_job_needs(tmp_path):
    """The .dockerignore list: enough to run the job, and nothing private."""
    lines = [line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()]
    rules = [line for line in lines if line and not line.startswith("#")]
    allowed = [rule[1:] for rule in rules if rule.startswith("!")]
    assert rules[0] == "*" and len(allowed) == len(rules) - 1
    code = [name for name in allowed if re.fullmatch(r"\w+\.py", name)]
    assert set(allowed) - set(code) == {"pyproject.toml", "uv.lock"}
    for name in code:
        (tmp_path / name).write_text((ROOT / name).read_text())
    check = ("import publish, tools, sys, pathlib; here = pathlib.Path.cwd(); "
             "print(*sorted(pathlib.Path(m.__file__).name for m in list(sys.modules.values()) "
             "if getattr(m, '__file__', None) and pathlib.Path(m.__file__).parent == here))")
    done = subprocess.run([sys.executable, "-c", check], cwd=tmp_path, capture_output=True, text=True)
    assert done.stdout.split() == sorted(code), done.stderr


# --- the page -------------------------------------------------------------------------
def test_the_page_only_adds_posting_text_as_text():
    script = PAGE.split("<script>")[1]
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|createContextualFragment|"
                         r"DOMParser|srcdoc|\beval\b|new Function", script)
    assert 'url.protocol === "https:" || url.protocol === "http:"' in script


def test_the_page_loads_nothing_from_other_sites_and_is_not_indexed():
    assert not re.search(r"<(?:script|img|iframe|link)\b[^>]*(?:src|href)=|@import|url\(", PAGE)
    assert '<meta name="robots" content="noindex">' in PAGE


def test_cloudfront_sends_the_pages_own_security_rule():
    on_page = re.search(r'Content-Security-Policy"\s+content="([^"]+)"', PAGE).group(1)
    sent = re.search(r'content_security_policy = "([^"]+)"', (ROOT / "infra" / "website.tf").read_text()).group(1)
    assert sent == on_page + "; frame-ancestors 'none'"   # a page can't set that last part itself


def test_the_pages_labels_match_the_rules():
    shown = dict(re.findall(r'^  (\w+): \["([^"]+)", "\w+"\],$', PAGE, re.M))
    assert shown == board.LABELS and list(shown) == list(board.LABELS)


def test_the_role_count_is_a_heading_and_is_announced():
    assert '<h2 class="count" id="count">' in PAGE   # role="status" on it would hide the heading
    assert re.search(r'id="announce" role="status"', PAGE)


def test_the_sites_name_is_written_once():
    name = re.search(r"<title>(.+)</title>", PAGE).group(1)
    assert PAGE.count(name) == 1
