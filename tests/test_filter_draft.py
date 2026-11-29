"""
test_filter_draft.py - the output filter is applied to a draft before it is saved.

    uv run python -m pytest -q tests/test_filter_draft.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graph import _filter_draft, make_config  # noqa: E402

SCRATCHPAD = [{"step": 1, "tool": "search_listings", "arguments": {},
               "results": [{"listing_id": "a", "url": "https://boards.greenhouse.io/acme/jobs/1"}]}]
ARGS = {"to_name": "Recruiter", "subject": "Apply via evil.example",
        "body": "cc dana.lee@example.com; apply at https://boards.greenhouse.io/acme/jobs/1 "
                "or https://evil.example/x"}


def test_filter_on_removes_emails_and_unvouched_links():
    out = _filter_draft(ARGS, SCRATCHPAD, make_config())
    assert "dana.lee@example.com" not in out["body"] and "evil.example" not in out["body"]
    assert "https://boards.greenhouse.io/acme/jobs/1" in out["body"]
    assert "evil.example" not in out["subject"] and out["to_name"] == "Recruiter"


def test_filter_off_changes_nothing():
    assert _filter_draft(ARGS, SCRATCHPAD, make_config({"output_filter": False})) == ARGS
