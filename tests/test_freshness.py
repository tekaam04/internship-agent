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
