"""
test_visits.py - the public board's anonymous visitor counts (no network).
"""
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import visits  # noqa: E402

PAGE = (ROOT / "site" / "index.html").read_text()


def _line(query, date="2027-01-05", time="15:00:00", stem="/count.txt"):
    return {"date": date, "time": time, "cs-uri-stem": stem, "cs-uri-query": query, "sc-status": "200"}


def test_logs_are_read_zipped_or_not_and_bad_lines_are_skipped(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "1.gz").write_bytes(gzip.compress((json.dumps(_line("visit=first")) + "\n").encode()))
    (tmp_path / "2.json").write_text(json.dumps(_line("visit=again")) + "\nnot json\n[]\n")
    (tmp_path / "board.json").write_text(json.dumps(_line("visit=first")))   # the names, not a log
    assert sorted(kind for _, kind, _, _ in visits.events(visits.read_logs(tmp_path))) == ["again", "first"]


def test_only_real_counts_are_counted():
    lines = [_line("visit=first&from=penn"), _line("open=abc"), _line("visit%3Dagain"),
             _line("-"), _line(None), _line("visit=lots"), _line("open=%1B%5B2J"), _line("visit=first&from=%1B%5B2J"), _line("visit=first", stem="/board.json"),
             {"cs-uri-stem": "/count.txt", "cs-uri-query": "visit=first"}]
    assert [event[1:] for event in visits.events(lines)] == [
        ("first", None, "penn"), ("open", "abc", "(no group link)"), ("again", None, "(no group link)")]


def test_days_and_weeks_are_new_yorks():
    [(when, *_)] = visits.events([_line("visit=first", date="2027-01-04", time="03:00:00")])   # Sunday night there
    assert f"{when:%a %b %d}" == "Sun Jan 03" and when.isocalendar()[:2] == (2026, 53)


def test_the_report_adds_up():
    lines = [_line("visit=first&from=penn"), _line("visit=again"), _line("open=a"), _line("open=a"), _line("open=gone")]
    text = visits.report(visits.events(lines), {"a": "Intern, Acme"})
    rows = {line[:9].strip(): line.split()[1:] for line in text.splitlines() if line}
    assert rows["2027-W01"] == ["1", "2", "3"]
    assert rows["penn"] == ["1", "0"]
    assert "    2  Intern, Acme" in text and "    1  gone" in text
    assert "No visits" in visits.report([], {})


def test_the_log_keeps_nothing_about_who_visited():
    """The page promises this. AWS saves the IP address when no fields are chosen."""
    setup = (ROOT / "infra" / "visits.tf").read_text()
    [fields] = re.findall(r"record_fields\s*=\s*\[([^\]]*)\]", setup)
    assert re.findall(r'"([^"]+)"', fields) == ["date", "time", "cs-uri-stem", "cs-uri-query", "sc-status"]


def test_the_page_saves_only_the_week_and_the_off_switch():
    assert set(re.findall(r'\bremember\("(\w+)"', PAGE)) == {"week", "count"}
    assert PAGE.count("localStorage.setItem") == 1 and "document.cookie" not in PAGE
    assert (ROOT / "site" / "count.txt").exists()
