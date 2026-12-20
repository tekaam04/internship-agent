"""
test_web.py - the web server's run-id checks and runs list, and run_request's
error cases. graph.run and the list refresh are mocked: no model calls, no network.
"""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import refresh  # noqa: E402
import run_agent  # noqa: E402
import usage  # noqa: E402
import web  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent.parent / "profiles" / "template.json"


# --- run ids -----------------------------------------------------------------
@pytest.mark.parametrize("run_id", ["20261219-234904", "1", "2026-12-19"])
def test_valid_run_ids(run_id):
    assert web.valid_run_id(run_id)


@pytest.mark.parametrize("run_id", ["", "../secrets", "..", "20261219-234904.json", "a1",
                                    "/etc/passwd", "2026%2F..", "1 2", "1\n", "9" * 41])
def test_invalid_run_ids(run_id):
    assert not web.valid_run_id(run_id)


def test_run_path_only_finds_existing_valid_files(tmp_path):
    (tmp_path / "20261219-234904.json").write_text("{}")
    (tmp_path.parent / "secret.json").write_text("{}")
    assert web.run_path("20261219-234904", tmp_path) == tmp_path / "20261219-234904.json"
    assert web.run_path("20261219-000000", tmp_path) is None
    assert web.run_path("../secret", tmp_path) is None


# --- runs list ---------------------------------------------------------------
def _save(folder, run_id, record):
    (folder / f"{run_id}.json").write_text(json.dumps(record))


def test_list_runs_newest_first_and_tolerant(tmp_path):
    _save(tmp_path, "20261218-090000", {"request": "older", "result": {"roles": [{}, {}]},
                                        "totals": {"cost_usd": 0.01}})
    _save(tmp_path, "20261219-120000", {"request": "newer", "result": {"roles": []},
                                        "totals": {"cost_usd": 0.002}})
    _save(tmp_path, "20261217-080000", {"request": "no result or totals"})
    (tmp_path / "20261216-080000.json").write_text("not json")
    _save(tmp_path, "notes", {"request": "bad name"})
    runs = web.list_runs(tmp_path)
    assert [r["id"] for r in runs] == ["20261219-120000", "20261218-090000", "20261217-080000"]
    assert runs[0] == {"id": "20261219-120000", "request": "newer", "time": "2026-12-19T12:00:00",
                       "roles": 0, "cost_usd": 0.002}
    assert runs[1]["roles"] == 2
    assert runs[2]["roles"] == 0 and runs[2]["cost_usd"] is None


def test_list_runs_missing_folder(tmp_path):
    assert web.list_runs(tmp_path / "nope") == []


# --- run_request errors (graph.run and refresh mocked) ------------------------
@pytest.fixture
def no_agent(monkeypatch, tmp_path):
    """Fail the test if the agent or a download would run; save runs in tmp_path."""
    def boom(*args, **kwargs):
        raise AssertionError("graph.run must not be called")
    monkeypatch.setattr(run_agent, "run", boom)
    monkeypatch.setattr(refresh, "ensure_fresh", lambda: "2026-12-19")
    monkeypatch.setattr(refresh, "loaded_snapshot", lambda: "2026-12-19")
    monkeypatch.setattr(usage, "budget_status", lambda: (0.0, None))
    monkeypatch.setattr(run_agent, "RUNS", tmp_path / "runs")


def test_run_request_no_profile(no_agent, tmp_path):
    with pytest.raises(run_agent.NoProfileError, match="Profile not found"):
        run_agent.run_request("x", profile_path=tmp_path / "missing.json")


def test_run_request_bad_profile(no_agent, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(run_agent.BadProfileError, match="Profile error"):
        run_agent.run_request("x", profile_path=bad)


def test_run_request_over_budget(no_agent, monkeypatch):
    monkeypatch.setattr(usage, "budget_status", lambda: (5.0, 5.0))
    with pytest.raises(run_agent.OverBudgetError, match="Monthly budget reached"):
        run_agent.run_request("x", profile_path=TEMPLATE)


def test_run_request_no_listings(no_agent, monkeypatch):
    monkeypatch.setattr(refresh, "ensure_fresh", lambda: None)
    with pytest.raises(run_agent.NoListingsError, match="No listings loaded"):
        run_agent.run_request("x", profile_path=TEMPLATE)


def test_run_request_skip_refresh_uses_loaded_list(no_agent, monkeypatch):
    monkeypatch.setattr(refresh, "ensure_fresh",
                        lambda: (_ for _ in ()).throw(AssertionError("refreshed")))
    monkeypatch.setattr(refresh, "loaded_snapshot", lambda: None)
    with pytest.raises(run_agent.NoListingsError):
        run_agent.run_request("x", profile_path=TEMPLATE, refresh=False)


def test_run_request_saves_record(no_agent, monkeypatch, tmp_path):
    result = {"roles": [], "dropped": [], "failed_sources": [], "unsupported_requirements": [],
              "notes": "none"}
    trace = {"run_id": "r", "config": {}, "tool_calls": [], "llm_calls": []}
    monkeypatch.setattr(run_agent, "run", lambda request, profile, config: (result, trace))
    record = run_agent.run_request("find roles", profile_path=TEMPLATE, log=lambda m: None)
    saved = json.loads((tmp_path / "runs" / f"{record['id']}.json").read_text())
    assert saved["request"] == "find roles" and saved["result"] == result
    assert "id" not in saved and saved["totals"]["llm_calls"] == 0
    assert (tmp_path / "runs" / f"{record['id']}.md").exists()


# --- the server ----------------------------------------------------------------
@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(run_agent, "RUNS", tmp_path)
    _save(tmp_path, "20261219-120000", {"request": "hello", "result": {"roles": []}})
    httpd = web.Server(("127.0.0.1", 0), web.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _get(url, headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_server_routes(server):
    assert _get(server + "/api/runs")[1][0]["id"] == "20261219-120000"
    status, record = _get(server + "/api/runs/20261219-120000")
    assert status == 200 and record["request"] == "hello"
    assert _get(server + "/api/runs/..%2F..%2Fpyproject")[0] == 404
    assert _get(server + "/api/runs/20200101-000000")[0] == 404


def test_server_refuses_other_hosts(server):
    assert _get(server + "/api/runs", {"Host": "evil.example:8000"})[0] == 403
    assert _get(server + "/api/runs", {"Origin": "https://evil.example"})[0] == 403


def test_server_busy(server, monkeypatch):
    assert web.RUN_LOCK.acquire(blocking=False)
    try:
        req = urllib.request.Request(server + "/api/run", data=b'{"request": "x"}',
                                     headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as info:
            urllib.request.urlopen(req)
        assert info.value.code == 409
    finally:
        web.RUN_LOCK.release()
