"""
test_scan_failures.py - one bad posting or saved file must not stop the daily scan (no network).
"""
import http.client
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import db  # noqa: E402
import scan  # noqa: E402
import sources  # noqa: E402

URL = "https://api.ashbyhq.com/posting-api/job-board/acme"


class _Response:
    """A connection that opens, then answers with ``body`` or fails while being read."""

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


def _answer(monkeypatch, body):
    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda *a, **k: _Response(body))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty HTTP cache where every saved copy counts as old."""
    monkeypatch.setattr(sources, "HTTP_CACHE", tmp_path)
    monkeypatch.setattr(sources, "CACHE_MAX_AGE_H", 0)
    return tmp_path


@pytest.mark.parametrize("failure", [
    ConnectionResetError(54, "Connection reset by peer"),
    http.client.IncompleteRead(b"{"),
    TimeoutError("The read operation timed out"),
    b"",
    b"\xff\xfe",
])
def test_a_failed_read_is_a_source_error(cache, monkeypatch, failure):
    _answer(monkeypatch, failure)
    with pytest.raises(sources.SourceError):
        sources.http_get_json(URL)


def test_a_dropped_connection_uses_the_saved_copy(cache, monkeypatch):
    _answer(monkeypatch, b'{"jobs": []}')
    sources.http_get_json(URL)
    _answer(monkeypatch, ConnectionResetError(54, "Connection reset by peer"))
    assert sources.http_get_json(URL) == {"jobs": []}


@pytest.mark.parametrize("damaged", ["", '{"url": "x", "bo', "[]"])
def test_a_damaged_saved_copy_is_fetched_again(cache, monkeypatch, damaged):
    monkeypatch.setattr(sources, "CACHE_MAX_AGE_H", 24)
    _answer(monkeypatch, b'{"jobs": []}')
    sources.http_get_json(URL)
    [path] = cache.iterdir()
    path.write_text(damaged)
    with pytest.raises(sources.SourceError, match="not saved"):
        sources.http_get_json(URL, cache_only=True)
    assert sources.http_get_json(URL) == {"jobs": []}
    assert json.loads(path.read_text())["body"] == {"jobs": []}


def test_an_interrupted_save_keeps_the_old_copy(cache, monkeypatch):
    path = cache / "saved.json"
    sources._write_saved(path, URL, {"jobs": [1]})

    def stop_halfway(value, f):
        f.write('{"url"')
        raise OSError("disk full")
    monkeypatch.setattr(sources.json, "dump", stop_halfway)
    with pytest.raises(OSError, match="disk full"):
        sources._write_saved(path, URL, {"jobs": [2]})
    assert sources._read_saved(path)["body"] == {"jobs": [1]}
    assert list(cache.iterdir()) == [path]   # no temporary file left behind


def test_one_bad_posting_does_not_stop_the_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "agent.db")
    names = ["good", "reset", "odd", "odd deadline", "gone", "good2"]
    with db.connect() as conn:
        conn.executemany(
            "INSERT INTO listings (id, company, title, url, ats, active) VALUES (?, ?, 'Intern', ?, 'ashby', 1)",
            [(n, n, n) for n in names])

    def fake_fetch(url, company, ats):
        if url == "reset":
            raise ConnectionResetError(54, "Connection reset by peer")
        if url == "odd":
            return {}   # no description
        if url == "odd deadline":
            return {"description": "", "deadline": {"date": "2027-01-15"}}
        if url == "gone":
            raise sources.SourceError("posting closed or removed", status=404)
        return {"description": "We do not offer visa sponsorship.", "deadline": None}
    monkeypatch.setattr(scan, "fetch_posting", fake_fetch)

    assert scan.scan(workers=2) == {"ok": 3, "error": 2, "closed": 1}
    stored = scan.stored_postings(names)
    assert stored["good2"]["text"] == "We do not offer visa sponsorship."
    assert stored["reset"]["status"] == stored["odd"]["status"] == "error"
    with db.connect(readonly=True) as conn:
        [error] = conn.execute("SELECT error FROM posting_facts WHERE listing_id = 'reset'").fetchone()
    assert "ConnectionResetError" in error
