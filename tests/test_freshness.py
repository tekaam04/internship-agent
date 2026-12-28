"""
test_freshness.py - the HTTP cache expiry and the snapshot refresh helpers (no network).
"""
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import refresh  # noqa: E402
import sources  # noqa: E402

URL = "https://boards-api.greenhouse.io/v1/boards/acme/jobs/1?content=true"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty HTTP cache, a 24-hour max age, and a fake fetch that counts calls."""
    monkeypatch.setattr(sources, "HTTP_CACHE", tmp_path)
    monkeypatch.setattr(sources, "CACHE_MAX_AGE_H", 24)
    calls = []

    def fake_fetch(url, path, result={"title": "new"}):
        calls.append(url)
        if isinstance(result, Exception):
            raise result
        path.write_text(json.dumps({"url": url, "body": result}))
        return result
    monkeypatch.setattr(sources, "_fetch_and_save", fake_fetch)
    return tmp_path, calls, monkeypatch, fake_fetch


def _save(folder, body, age_h):
    import hashlib
    path = folder / f"{hashlib.sha256(URL.encode()).hexdigest()}.json"
    path.write_text(json.dumps({"url": URL, "body": body}))
    then = time.time() - age_h * 3600
    os.utime(path, (then, then))
    return path


def test_fresh_copy_is_reused(cache):
    folder, calls, _, _ = cache
    _save(folder, {"title": "old"}, age_h=1)
    assert sources.http_get_json(URL) == {"title": "old"}
    assert calls == []


def test_old_copy_is_fetched_again(cache):
    folder, calls, _, _ = cache
    _save(folder, {"title": "old"}, age_h=30)
    assert sources.http_get_json(URL) == {"title": "new"}
    assert calls == [URL]


def test_outage_falls_back_to_old_copy(cache):
    folder, _, monkeypatch, fake = cache
    _save(folder, {"title": "old"}, age_h=30)
    monkeypatch.setattr(sources, "_fetch_and_save",
                        lambda u, p: fake(u, p, sources.SourceError("unreachable")))
    assert sources.http_get_json(URL) == {"title": "old"}


def test_removed_posting_is_not_hidden_by_old_copy(cache):
    folder, _, monkeypatch, fake = cache
    _save(folder, {"title": "old"}, age_h=30)
    monkeypatch.setattr(sources, "_fetch_and_save",
                        lambda u, p: fake(u, p, sources.SourceError("gone", status=404)))
    with pytest.raises(sources.SourceError, match="closed or removed"):
        sources.greenhouse_job("https://job-boards.greenhouse.io/acme/jobs/1")


def test_latest_snapshot_and_prune(tmp_path, monkeypatch):
    for name in ["2026-10-31"] + [f"2026-12-{d:02d}" for d in range(1, 11)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "simplify_listings.json.gz").write_bytes(b"")
    monkeypatch.setattr(sources, "SNAPSHOTS", tmp_path)
    assert sources.latest_snapshot() == "2026-12-10"
    removed = refresh._prune()
    left = sorted(p.name for p in tmp_path.iterdir())
    assert removed == ["2026-12-01", "2026-12-02", "2026-12-03"]
    assert left[0] == "2026-10-31" and len(left) == 1 + refresh.KEEP_SNAPSHOTS


@pytest.mark.parametrize("loaded, refreshes", [("today", 0), ("2026-10-31", 1), (None, 1)])
def test_a_run_refreshes_only_when_the_list_is_older_than_today(monkeypatch, loaded, refreshes):
    """After the 8:00 refresh (scripts/daily_refresh.sh), the day's runs use its list."""
    from datetime import date
    today = date.today().isoformat()
    calls = []
    monkeypatch.setattr(refresh, "loaded_snapshot", lambda: today if loaded == "today" else loaded)
    monkeypatch.setattr(refresh, "refresh", lambda day: calls.append(day) or {
        "listings": 1, "scanned": None})
    assert refresh.ensure_fresh() == today
    assert calls == [today] * refreshes


def test_daily_job_reads_postings_again_each_morning():
    """Copies saved by yesterday's 8:00 refresh must count as old at 8:00 today."""
    import plistlib
    template = Path(__file__).resolve().parent.parent / "scripts" / "daily-refresh.plist.template"
    job = plistlib.loads(template.read_bytes())
    assert job["ProgramArguments"][1:] == ["run", "python", "refresh.py", "--log", "data/refresh.log"]
    assert job["StartCalendarInterval"] == {"Hour": 8, "Minute": 0}
    assert float(job["EnvironmentVariables"]["HTTP_CACHE_MAX_AGE_H"]) < 23


@pytest.mark.skipif(sys.platform != "darwin", reason="uses plutil (macOS)")
def test_daily_job_script_fills_in_the_paths(tmp_path):
    import plistlib
    import shutil
    import subprocess
    repo = tmp_path / "my <repo> & co"
    (repo / "scripts").mkdir(parents=True)
    for source in (Path(__file__).resolve().parent.parent / "scripts").iterdir():
        shutil.copy(source, repo / "scripts")
    uv = tmp_path / "bin" / "uv"
    uv.parent.mkdir()
    uv.write_text("#!/bin/sh\n")
    uv.chmod(0o755)
    out = subprocess.run([str(repo / "scripts" / "daily_refresh.sh"), "print"], check=True,
                         capture_output=True, env={"PATH": f"{uv.parent}:/usr/bin:/bin", "HOME": str(tmp_path)})
    job = plistlib.loads(out.stdout)
    assert job["ProgramArguments"] [:4] == [str(uv), "run", "python", "refresh.py"]
    assert job["WorkingDirectory"] == str(repo.resolve())
    # launchd may not open files in Downloads, where the project can be.
    assert job["StandardOutPath"] == job["StandardErrorPath"] == \
        str(tmp_path / "Library/Logs/internship-agent-refresh.log")
    assert not (tmp_path / "Library").exists()   # print installs nothing


def test_log_option_appends_output_and_errors(tmp_path):
    import subprocess
    log = tmp_path / "refresh.log"
    log.write_text("earlier\n")
    code = f"import refresh, sys; refresh._log_to({str(log)!r}); print('out'); sys.exit('failed')"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=Path(refresh.__file__).parent)
    assert done.returncode == 1 and done.stdout == done.stderr == ""
    text = log.read_text()
    assert text.startswith("earlier\n--- 20") and "out\n" in text and "failed\n" in text


# --- retrying the list download --------------------------------------------------
@pytest.fixture
def flaky_site(tmp_path, monkeypatch):
    """A site that gives ``answers`` in turn (an exception is raised), then times out."""
    monkeypatch.setattr(sources, "SNAPSHOTS", tmp_path)
    waits, answers = [], []
    monkeypatch.setattr(sources.time, "sleep", waits.append)

    def request(url):
        answer = answers.pop(0) if answers else sources.SourceError("timed out")
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(sources, "_request_json", request)
    return waits, answers


def test_list_download_is_retried_after_a_timeout(flaky_site):
    waits, answers = flaky_site
    answers += [sources.SourceError("timed out"), sources.SourceError("reset"), [{"id": "a"}]]
    sources.save_simplify_snapshot("2026-12-28", retry_unreachable=True)
    assert sources.load_simplify_snapshot("2026-12-28") == [{"id": "a"}]
    assert waits == list(sources._RETRY_WAITS_S[:2])


def test_list_download_gives_up_and_saves_nothing(flaky_site, tmp_path):
    waits, _ = flaky_site
    with pytest.raises(sources.SourceError, match="timed out"):
        sources.save_simplify_snapshot("2026-12-28", retry_unreachable=True)
    assert waits == list(sources._RETRY_WAITS_S)
    assert list(tmp_path.iterdir()) == []


def test_missing_list_is_not_retried(flaky_site):
    waits, answers = flaky_site
    answers += [sources.SourceError("gone", status=404)]
    with pytest.raises(sources.SourceError, match="gone"):
        sources.save_simplify_snapshot("2026-12-28", retry_unreachable=True)
    assert waits == []


def test_a_run_does_not_wait_when_offline(flaky_site, monkeypatch):
    waits, _ = flaky_site
    monkeypatch.setattr(refresh, "loaded_snapshot", lambda: "2026-10-31")
    assert refresh.ensure_fresh() == "2026-10-31"
    assert waits == []


def test_the_command_retries_the_download(flaky_site, monkeypatch):
    """The 8:00 job runs this command."""
    waits, _ = flaky_site
    monkeypatch.setattr(sys, "argv", ["refresh.py"])
    with pytest.raises(SystemExit, match="Refresh failed"):
        refresh.main()
    assert waits == list(sources._RETRY_WAITS_S)
