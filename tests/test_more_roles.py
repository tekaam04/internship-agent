"""Tests for searching several target roles per request (no model, no network)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import db
import graph
import tools
from test_search_fixes import PROFILE, _row

STUDENT = {**PROFILE, "projects": [], "target_roles": ["software engineering", "machine learning",
                                                       "AI", "full-stack", "computer vision"]}
BROAD = "software engineering or AI internships anywhere in the US"


@pytest.fixture
def big_db(tmp_path, monkeypatch):
    """A list with roles in every target role; one is found by two searches."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "agent.db")
    rows = [_row(f"swe{i}", f"Soft{i}", "Software Engineer Intern", ["NYC"], ats="other",
                 posted=1_800_000_000 - i) for i in range(12)]
    rows += [_row("fs", "Stacky", "Full-Stack Engineer Intern", ["NYC"], posted=1_700_000_000),
             _row("cv", "Seeing", "Computer Vision Intern", ["NYC"], posted=1_700_100_000),
             _row("ml", "Learny", "Machine Learning Intern", ["NYC"], ats="other", posted=1_700_200_000),
             _row("ai", "Thinky", "AI Intern", ["NYC"], ats="other", posted=1_700_300_000),
             _row("fix", "Fixit", "Maintenance Intern", ["NYC"], ats="other")]
    rows = [r[:3] + ("Hardware",) + r[4:] if r[0] in ("cv", "ml", "ai", "fix") else r for r in rows]
    with db.connect() as conn:
        conn.executemany("INSERT INTO listings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


@pytest.fixture
def play(monkeypatch, big_db):
    """Run the graph with scripted model replies; returns (result, records, model prompts)."""
    monkeypatch.setitem(graph.TOOLS, "get_job_detail", lambda arguments, context=None: {
        "listing_id": arguments["listing_id"], "company": "C", "title": "T", "location": "NYC",
        "deadline": None, "url": "u", "description": "Python", "eligibility_text": []})
    monkeypatch.setattr(graph, "save_run", lambda *a, **k: None)

    def run(request, *replies, profile=STUDENT):
        prompts, queue = [], list(replies)

        def ask(prompt, **kwargs):
            prompts.append(prompt)
            reply = queue.pop(0)
            return json.dumps(reply), {"input_tokens": 1, "output_tokens": 1}
        monkeypatch.setattr(graph, "complete_with_usage", ask)
        result, trace = graph.run(request, profile, {"memory": False})
        assert not queue, "the model was asked fewer times than expected"
        return result, trace["tool_calls"], prompts
    return run


def _search(**arguments):
    return {"tool": "search_listings", "arguments": arguments}


def _answer(*ids):
    return {"answer": {"roles": [{"listing_id": i, "fit_reason": "x"} for i in ids], "notes": ""}}


def _searched(records):
    return [r["arguments"].get("category") or r["arguments"].get("keywords")
            for r in records if r["tool"] == "search_listings"]


def test_general_request_searches_every_target_role_with_two_model_calls(play):
    ids = [f"swe{i}" for i in range(8)] + ["fs", "cv", "ml", "ai"]
    result, records, prompts = play(BROAD, _search(category="Software", location="United States"),
                                    _answer(*reversed(ids)))
    assert _searched(records) == ["Software", "machine learning", "ai", "full stack", "computer vision"]
    assert all(r["arguments"]["location"] == "United States" for r in records
               if r["tool"] == "search_listings")
    assert {r["arguments"]["listing_id"] for r in records if r["tool"] == "get_job_detail"} == {"fs", "cv"}
    assert len(prompts) == 2
    # Ranked by the code checks, then newest, whatever order the model used.
    assert [r["listing_id"] for r in result["roles"]] == \
        [f"swe{i}" for i in range(8)] + ["ai", "ml", "cv", "fs"]
    assert [r["rank"] for r in result["roles"]] == list(range(1, 13))


def test_short_answer_is_asked_once_for_the_roles_left_out(play):
    result, _, prompts = play(BROAD, _search(category="Software"), _answer("swe0", "ai"),
                              _answer("cv", "ml", "swe1", "swe0"))
    # The second question is about the missing roles only, not the whole run again.
    assert len(prompts) == 3 and '"cv"' in prompts[2] and '"swe0"' not in prompts[2]
    assert [r["listing_id"] for r in result["roles"]] == ["swe0", "swe1", "ai", "ml", "cv"]


def test_never_more_than_the_maximum(play):
    ids = [f"swe{i}" for i in range(12)] + ["fs", "cv", "ml", "ai"]
    result, _, _ = play(BROAD, _search(category="Software"), _answer(*ids))
    assert len(result["roles"]) == graph.MAX_ROLES


def test_company_request_stays_narrow(play):
    result, records, prompts = play("roles at Soft3", _search(keywords="Soft3"), _answer("swe3"))
    assert _searched(records) == ["Soft3"]
    assert len(prompts) == 2 and [r["listing_id"] for r in result["roles"]] == ["swe3"]


def test_answer_is_held_while_postings_are_read(play):
    """A narrow answer is sent back once, and the reads need no model call."""
    _, records, prompts = play("roles at Stacky", _search(keywords="Stacky"), _answer("fs"), _answer("fs"))
    assert [r["tool"] for r in records] == ["search_listings", "get_job_detail"]
    assert len(prompts) == 3


def _state(request, *searches, profile=STUDENT):
    return {"request": request, "profile": profile, "scratchpad": [
        {"tool": "search_listings", "arguments": a, "results": []} for a in searches]}


@pytest.mark.parametrize("request_text, expected", [
    ("internships that fit me", ["Software", "machine learning", "ai", "full stack", "computer vision"]),
    ("software internships", ["Software", "full stack"]),
    ("AI internships", ["machine learning", "ai", "computer vision"]),
    ("computer vision internships", ["computer vision"]),
    ("full-stack roles", ["full stack"]),
    ("quant internships in NYC", []),
])
def test_angles_follow_the_request(request_text, expected):
    angles = graph._angles(_state(request_text))
    assert [a.get("category") or a.get("keywords") for a in angles] == expected


@pytest.mark.parametrize("request_text, arguments, broad", [
    (BROAD, {"category": "Software"}, True),
    (BROAD, {"keywords": "software engineer intern"}, True),
    (BROAD, {"keywords": "full stack"}, True),
    ("roles at Stripe", {"keywords": "Stripe"}, False),
    ("software roles at Stripe", {"keywords": "Stripe", "category": "Software"}, False),
    ("draft an email about a software role", {"category": "Software"}, False),
])
def test_is_broad(request_text, arguments, broad):
    assert graph._is_broad(_state(request_text, arguments)) is broad


def test_not_broad_before_any_search():
    assert not graph._is_broad(_state(BROAD))


def test_missing_searches_cover_each_place_and_stop_at_the_limit():
    state = _state("software internships", {"category": "Software", "location": "NYC"},
                   {"category": "Software", "location": "Boston", "posted_after": "2026-12-01"})
    assert graph._missing_searches(state) == [
        {"keywords": "full stack", "location": "NYC", "limit": graph.ANGLE_LIMIT},
        {"keywords": "full stack", "location": "Boston", "posted_after": "2026-12-01",
         "limit": graph.ANGLE_LIMIT}]
    many = [{"category": "Software", "location": f"City{i}"} for i in range(graph.MAX_SEARCHES)]
    assert graph._missing_searches(_state("software internships", *many)) == []


def test_candidates_leave_out_failed_checks_and_closed_postings(big_db):
    listing = lambda i, **checks: {**tools.listing_summary(db.listing_rows([i])[i]),
                                   "constraints": {"sponsorship": "unknown", "class_year": "pass",
                                                   "location": "pass", **checks}}
    state = {"scratchpad": [
        {"tool": "search_listings", "arguments": {}, "results": [
            listing("swe0", sponsorship="fail"), listing("swe1", class_year="fail"),
            listing("swe2"), listing("swe3", sponsorship="pass"), listing("fs")]},
        {"tool": "search_listings", "arguments": {}, "results": [listing("fs"), listing("cv")]},
        {"tool": "get_job_detail", "arguments": {"listing_id": "cv"}, "results": [],
         "error": "SourceError: posting closed or removed: x"}]}
    assert [c["listing_id"] for c in graph._candidates(state)] == ["swe3", "swe2", "fs"]


def test_candidates_use_the_opened_posting(big_db):
    ok = {"sponsorship": "unknown", "class_year": "pass", "location": "pass"}
    listing = {**tools.listing_summary(db.listing_rows(["fs"])["fs"]), "constraints": ok}
    opened = {"listing_id": "fs", "constraints": {
        name: {"status": "fail" if name == "class_year" else status, "evidence": ""}
        for name, status in ok.items()}}
    search = {"tool": "search_listings", "arguments": {}, "results": [listing]}
    assert graph._candidates({"scratchpad": [search]})
    assert graph._candidates({"scratchpad": [
        search, {"tool": "get_job_detail", "arguments": {"listing_id": "fs"}, "results": opened}]}) == []


def test_short_keywords_match_whole_words(big_db):
    ids = [r["listing_id"] for r in tools.search_listings({"keywords": "AI"})]
    assert ids == ["ai"]   # not "Maintenance"


def test_target_role_keywords_do_not_bring_back_refusals(big_db):
    with db.connect() as conn:
        conn.execute("INSERT INTO posting_facts VALUES ('fs', '2026-12-19', 'ok', ?, NULL, NULL)",
                     (json.dumps(["We do not offer visa sponsorship."]),))
    context = {"profile": STUDENT}
    assert tools.search_listings({"keywords": "full stack"}, context) == []
    assert [r["listing_id"] for r in tools.search_listings({"keywords": "Stacky"}, context)] == ["fs"]


def test_prompt_shows_each_listing_once_without_links():
    listing = {"listing_id": "a", "company": "C", "url": "https://x.example", "duplicate_ids": ["b"],
               "locations": [f"City {i}" for i in range(9)]}
    record = {"step": 1, "tool": "search_listings", "arguments": {}, "results": [listing]}
    text = graph._format_evidence([record, {**record, "step": 2}])
    assert text.count('"listing_id": "a"') == 1
    assert "x.example" not in text and "and 3 more" in text
    assert len(listing["locations"]) == 9   # the record itself is unchanged
