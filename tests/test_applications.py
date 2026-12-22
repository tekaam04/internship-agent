"""Tests for saved / applied / not interested statuses (temporary database, no model, no network)."""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import applications  # noqa: E402
import db  # noqa: E402
import graph  # noqa: E402
import run_agent  # noqa: E402
import web  # noqa: E402
from test_search_fixes import PROFILE, _ids, _row, listings_db  # noqa: E402,F401
from tools import search_listings  # noqa: E402


def _search(**arguments):
    return search_listings({"category": "Software", **arguments}, {"profile": PROFILE})


def test_applied_and_not_interested_leave_search_and_saved_stays(listings_db):
    applications.set_status("new-unknown", "applied")
    applications.set_status("amz-phd", "not_interested")
    applications.set_status("sponsors", "saved")
    results = _search()
    assert _ids(results) == ["sponsors", "amz-nyc"]
    assert results[0]["saved"] is True and "saved" not in results[1]
    assert search_listings({"keywords": "Acme"}, {"profile": PROFILE}) == []


def test_a_status_covers_every_copy_of_the_role(listings_db):
    applications.set_status("amz-sea", "applied")
    assert not {"amz-nyc", "amz-sea"} & set(_ids(_search()))
    assert "amz-phd" in _ids(_search())   # other degrees: another role
    # Undo and change work from any copy, and leave one row per role.
    applications.set_status("amz-nyc", "saved")
    assert [(a["listing_id"], a["status"]) for a in applications.all_applications()] == [("amz-nyc", "saved")]
    assert applications.clear_status("amz-sea") is True
    assert applications.all_applications() == [] and applications.clear_status("amz-sea") is False
    assert "amz-nyc" in _ids(_search())


def _load(monkeypatch, *items):
    """Reload the listings the way a refresh does."""
    monkeypatch.setattr(db, "load_simplify_snapshot", lambda snapshot: [
        {"id": i, "company_name": company, "title": title, "category": "Software", "locations": ["NYC"],
         "terms": ["Summer 2027"], "degrees": ["Bachelor's"], "active": True, "url": f"https://x.example/{i}"}
        for i, company, title in items])
    db.load_listings("2026-12-22")


def test_status_survives_a_refresh(listings_db, monkeypatch):
    applications.set_status("new-unknown", "applied", on="2026-12-20")
    applications.set_status("sponsors", "saved", on="2026-12-21")
    # Acme's title was edited (same id); Goodco was posted again under a new id.
    _load(monkeypatch, ("new-unknown", "Acme", "Software Intern (Remote)"),
          ("sponsors-2", "Goodco", "Software Intern"), ("other", "Other", "Software Intern"))
    results = _search()
    assert _ids(results) == ["sponsors-2", "other"] or _ids(results) == ["other", "sponsors-2"]
    assert next(r for r in results if r["listing_id"] == "sponsors-2")["saved"] is True


def test_a_role_that_left_the_list_is_still_shown(listings_db, monkeypatch):
    applications.set_status("sponsors", "applied", on="2026-12-20")
    _load(monkeypatch, ("other", "Other", "Software Intern"))
    [item] = applications.all_applications()
    assert item == {"listing_id": "sponsors", "status": "applied", "set_on": "2026-12-20",
                    "company": "Goodco", "title": "Software Intern", "locations": ["Austin, TX"],
                    "url": "https://jobs.example/sponsors", "deadline": "2027-01-15", "open": None}
    assert applications.set_status("sponsors", "saved")["status"] == "saved"
    assert applications.clear_status("sponsors") and applications.all_applications() == []


def test_unknown_role_or_status_is_refused(listings_db):
    with pytest.raises(KeyError):
        applications.set_status("nope", "saved")
    with pytest.raises(ValueError):
        applications.set_status("sponsors", "maybe")


def test_search_works_before_the_table_exists(listings_db):
    with db.connect() as conn:
        conn.execute("DROP TABLE applications")
    assert "sponsors" in _ids(_search())
    assert applications.all_applications() == []


def test_final_answer_marks_saved_and_leaves_out_applied(listings_db):
    applications.set_status("sponsors", "saved", on="2026-12-20")
    applications.set_status("new-unknown", "applied", on="2026-12-20")
    # Both reached the answer another way than search_listings.
    record = {"tool": "search_documents", "arguments": {}, "results": [
        {"listing_id": i, "text": "x"} for i in ("sponsors", "new-unknown")]}
    result = graph._finalize({"profile": PROFILE, "config": {}, "scratchpad": [record]}, {
        "notes": "", "roles": [{"listing_id": "new-unknown"}, {"listing_id": "sponsors"}]})
    [role] = result["roles"]
    assert role["listing_id"] == "sponsors"
    assert role["application"] == {"status": "saved", "set_on": "2026-12-20"}
    assert "Acme - Software Intern (applied 2026-12-20)" in result["notes"]


# --- the web routes ------------------------------------------------------------
@pytest.fixture
def server(listings_db, tmp_path, monkeypatch):
    monkeypatch.setattr(run_agent, "RUNS", tmp_path)
    (tmp_path / "20261219-120000.json").write_text(json.dumps(
        {"request": "x", "result": {"roles": [{"listing_id": "amz-nyc"}, {"listing_id": "sponsors"}]}}))
    httpd = web.Server(("127.0.0.1", 0), web.Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _call(url, body=None, **headers):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data,
                                     headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_web_set_list_and_undo(server):
    status, data = _call(server + "/api/status", {"listing_id": "amz-sea", "status": "applied"})
    assert status == 200 and data["application"]["status"] == "applied"
    assert [a["company"] for a in _call(server + "/api/applications")[1]] == ["Amazon"]
    # A past run shows the status as it is now, also for another copy of the role.
    roles = _call(server + "/api/runs/20261219-120000")[1]["result"]["roles"]
    assert roles[0]["application"]["status"] == "applied" and roles[1]["application"] is None
    assert _call(server + "/api/status", {"listing_id": "amz-sea", "status": None})[0] == 200
    assert _call(server + "/api/applications")[1] == []


@pytest.mark.parametrize("body, status", [
    ({"listing_id": "sponsors", "status": "maybe"}, 400), ({"listing_id": "sponsors"}, 400),
    ({"status": "saved"}, 400), ({"listing_id": 5, "status": "saved"}, 400),
    ({"listing_id": "nope", "status": "saved"}, 404), (["x"], 400)])
def test_web_refuses_bad_status(server, body, status):
    assert _call(server + "/api/status", body)[0] == status


def test_web_status_refuses_other_sites(server):
    body = {"listing_id": "sponsors", "status": "saved"}
    assert _call(server + "/api/status", body, Origin="https://evil.example")[0] == 403
    assert _call(server + "/api/applications")[1] == []
