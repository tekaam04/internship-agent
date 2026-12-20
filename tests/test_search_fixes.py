"""Tests for the search fixes: posting scan, ranking, duplicates, reading, dates."""
import json

import pytest

import db
import graph
from scan import stored_postings
from tools import merge_duplicates, search_listings

PROFILE = {"needs_sponsorship": True, "graduation": "May 2029",
           "preferred_locations": ["United States"]}


def _row(id_, company, title, locations, ats="greenhouse", posted=1_800_000_000,
         sponsorship="Other", degrees='["Bachelor\'s"]'):
    return (id_, company, title, "Software", json.dumps(locations), '["Summer 2027"]',
            degrees, sponsorship, posted, f"https://jobs.example/{id_}", ats, 1, "2026-12-19")


@pytest.fixture
def listings_db(tmp_path, monkeypatch):
    """A small agent.db with listings and scanned postings."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "agent.db")
    rows = [
        _row("new-unknown", "Acme", "Software Intern", ["NYC"], posted=1_800_000_300),
        _row("refuses", "NoVisa", "Software Intern", ["Boston, MA"], posted=1_800_000_200),
        _row("sponsors", "Goodco", "Software Intern", ["Austin, TX"], posted=1_800_000_100),
        _row("closed", "Gone", "Software Intern", ["Denver, CO"], posted=1_800_000_400),
        _row("amz-nyc", "Amazon", "SDE Intern", ["NYC"], ats="other", posted=1_800_000_050),
        _row("amz-sea", "Amazon", "SDE Intern", ["Seattle, WA"], ats="other", posted=1_800_000_040),
        _row("amz-phd", "Amazon", "SDE Intern", ["NYC"], ats="other", posted=1_800_000_030,
             degrees='["PhD"]'),
    ]
    facts = [
        ("refuses", "2026-12-19", "ok", json.dumps(["We are unable to sponsor visas for this role."]),
         None, None),
        ("sponsors", "2026-12-19", "ok", json.dumps(["Visa sponsorship is available."]),
         "2027-01-15", None),
        ("closed", "2026-12-19", "closed", "[]", None, "posting closed or removed"),
    ]
    with db.connect() as conn:
        conn.executemany("INSERT INTO listings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.executemany("INSERT INTO posting_facts VALUES (?, ?, ?, ?, ?, ?)", facts)
    return rows


def _ids(results):
    return [r["listing_id"] for r in results]


def test_search_ranks_sponsoring_roles_first_and_hides_refusals(listings_db):
    results = search_listings({"category": "Software"}, {"profile": PROFILE})
    ids = _ids(results)
    assert ids[0] == "sponsors"
    assert "refuses" not in ids
    assert "closed" not in ids


def test_search_keeps_a_refusing_role_when_named(listings_db):
    ids = _ids(search_listings({"keywords": "NoVisa"}, {"profile": PROFILE}))
    assert ids == ["refuses"]


def test_search_without_profile_keeps_date_order(listings_db):
    ids = _ids(search_listings({"category": "Software"}))
    assert ids[:3] == ["new-unknown", "refuses", "sponsors"]   # closed is still removed


def test_duplicates_merge_across_cities_but_not_degrees(listings_db):
    results = search_listings({"keywords": "Amazon"}, {"profile": PROFILE})
    by_id = {r["listing_id"]: r for r in results}
    assert set(by_id) == {"amz-nyc", "amz-phd"}
    assert by_id["amz-nyc"]["locations"] == ["NYC", "Seattle, WA"]
    assert by_id["amz-nyc"]["duplicate_ids"] == ["amz-sea"]
    assert by_id["amz-nyc"]["other_urls"] == ["https://jobs.example/amz-sea"]


def test_merge_keeps_one_link_when_urls_match():
    listings = [{"listing_id": "a", "company": "X", "title": "Intern", "locations": ["NYC"],
                 "url": "u", "_degrees": "[]"},
                {"listing_id": "b", "company": "x", "title": "Intern!", "locations": ["NYC"],
                 "url": "u", "_degrees": "[]"}]
    merged = merge_duplicates(listings)
    assert len(merged) == 1 and "other_urls" not in merged[0]


def test_stored_postings_reads_the_scan(listings_db):
    stored = stored_postings(["sponsors", "closed", "unknown-id"])
    assert stored["sponsors"]["text"] == "Visa sponsorship is available."
    assert stored["sponsors"]["deadline"] == "2027-01-15"
    assert stored["closed"]["status"] == "closed"
    assert "unknown-id" not in stored


def test_finalize_uses_the_scan_and_merges_duplicates_from_two_searches(listings_db):
    search = lambda ids: {"tool": "search_listings", "arguments": {},
                          "results": [graph.listing_summary(r) for r in
                                      db.listing_rows(ids).values()]}
    state = {"profile": PROFILE, "config": {},
             "scratchpad": [search(["sponsors", "amz-nyc"]), search(["amz-sea"])]}
    answer = {"notes": "", "roles": [
        {"listing_id": "sponsors", "fit_reason": "x", "key_requirements": []},
        {"listing_id": "amz-nyc", "fit_reason": "y", "key_requirements": []},
        {"listing_id": "amz-sea", "fit_reason": "z", "key_requirements": []}]}
    result = graph._finalize(state, answer)
    assert [r["listing_id"] for r in result["roles"]] == ["sponsors", "amz-nyc"]
    sponsors, amazon = result["roles"]
    assert sponsors["constraints"]["sponsorship"]["status"] == "pass"
    assert sponsors["deadline"] == "2027-01-15"
    assert amazon["locations"] == ["NYC", "Seattle, WA"]
    assert amazon["other_urls"] == ["https://jobs.example/amz-sea"]
    assert amazon["deadline"] == "not checked"


def _search_record(*listings):
    return {"tool": "search_listings", "arguments": {}, "results": [
        {"listing_id": i, "company": "C", "title": "T", "ats": ats} for i, ats in listings]}


def test_unread_postings_puts_answered_roles_first():
    state = {"scratchpad": [_search_record(("a", "greenhouse"), ("b", "workday"),
                                           ("c", "lever"), ("d", "ashby"))]}
    answer = {"roles": [{"listing_id": "d"}, {"listing_id": "b"}]}
    assert [l["listing_id"] for l in graph._unread_postings(state, answer)] == ["d", "a", "c"]


def test_unread_postings_stops_after_five_reads():
    reads = [{"tool": "get_job_detail", "arguments": {"listing_id": f"r{i}"}} for i in range(5)]
    state = {"scratchpad": [_search_record(("a", "greenhouse")), *reads]}
    assert graph._unread_postings(state, {"roles": []}) == []


def test_unread_postings_skips_opened_ones():
    state = {"scratchpad": [_search_record(("a", "greenhouse"), ("b", "lever")),
                            {"tool": "get_job_detail", "arguments": {"listing_id": "a"},
                             "error": "SourceError: posting closed or removed"}]}
    assert [l["listing_id"] for l in graph._unread_postings(state, {"roles": []})] == ["b"]


@pytest.mark.parametrize("request_text, expected", [
    ("software or AI internships anywhere in the US that could sponsor a visa", False),
    ("tell me about the Jane Street role", False),
    ("machine learning intern at Mayo", False),
    ("roles posted since Monday", True),
    ("new ML internships", True),
    ("internships from the last 3 days", True),
    ("jobs after Dec 1", True),
    ("anything from 2026-12-14", True),
])
def test_mentions_time(request_text, expected):
    assert graph.mentions_time(request_text) is expected


def test_unasked_date_filter_is_dropped(monkeypatch):
    calls = []
    monkeypatch.setitem(graph.TOOLS, "search_listings",
                        lambda arguments, context=None: calls.append(arguments) or [])
    monkeypatch.setattr(graph, "_add_constraints", lambda record, profile: None)
    request = json.dumps({"tool": "search_listings",
                          "arguments": {"category": "Software", "posted_after": "2026-12-01"}})
    state = {"request": "software internships in the US", "profile": {}, "config": {},
             "steps": 0, "messages": [request], "scratchpad": []}
    graph.tools_node(state)
    assert calls == [{"category": "Software"}]
