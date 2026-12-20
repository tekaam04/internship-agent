"""Tests for grounding.check_requirements: requirements must come from the posting."""
from grounding import check_requirements, is_supported

POSTING = """We are looking for a Software Engineering Intern. You are pursuing a
BS in Computer Science, graduating in 2028. Experienced in Python and SQL;
C++ is a plus. Minimum GPA of 3.0. You have built distributed systems or
web applications and enjoy programming."""


def test_paraphrased_requirements_are_kept():
    kept, removed = check_requirements(
        ["Experience with Python", "Proficiency in C++", "Pursuing a computer science degree",
         "Programming web applications"], POSTING)
    assert removed == []
    assert len(kept) == 4


def test_invented_requirements_are_removed():
    kept, removed = check_requirements(
        ["Python", "Kubernetes and Terraform", "Healthcare data experience"], POSTING)
    assert kept == ["Python"]
    assert removed == ["Kubernetes and Terraform", "Healthcare data experience"]


def test_numbers_must_match_exactly():
    assert is_supported("GPA of 3.0 or higher", POSTING)
    assert not is_supported("GPA of 3.5 or higher", POSTING)
    assert not is_supported("Graduating in 2027", POSTING)


def test_short_words_need_an_exact_match():
    # "Go" must not match "graduating" or "good" through a prefix.
    assert not is_supported("Go", POSTING)
    assert is_supported("SQL", POSTING)


def test_no_posting_text_removes_everything():
    kept, removed = check_requirements(["Python", "SQL"], None)
    assert kept == [] and removed == ["Python", "SQL"]


def test_requirement_of_only_filler_words_is_removed():
    assert not is_supported("Strong skills required", POSTING)


def test_finalize_removes_requirements_for_unread_postings(monkeypatch):
    import graph

    monkeypatch.setattr(graph, "listing_rows", lambda ids: {})
    listing = {"company": "", "title": "Intern", "locations": ["NYC"], "url": "",
               "date_posted": "2026-12-15"}
    state = {"profile": {}, "config": {}, "scratchpad": [
        {"tool": "search_listings", "arguments": {}, "results": [
            {**listing, "listing_id": "read", "company": "ReadCo", "url": "https://a.example/1"},
            {**listing, "listing_id": "unread", "company": "UnreadCo", "url": "https://a.example/2"}]},
        {"tool": "get_job_detail", "arguments": {"listing_id": "read"},
         "results": {"listing_id": "read", "deadline": None, "description": POSTING,
                     "eligibility_text": []}}]}
    answer = {"notes": "", "roles": [
        {"listing_id": "read", "fit_reason": "x", "key_requirements": ["Python", "Rust"]},
        {"listing_id": "unread", "fit_reason": "y", "key_requirements": ["Healthcare data"]}]}
    result = graph._finalize(state, answer)
    by_id = {r["listing_id"]: r for r in result["roles"]}
    assert by_id["read"]["key_requirements"] == ["Python"]
    assert by_id["unread"]["key_requirements"] == []
    assert result["unsupported_requirements"] == [
        {"listing_id": "read", "company": "ReadCo", "posting_read": True, "requirements": ["Rust"]},
        {"listing_id": "unread", "company": "UnreadCo", "posting_read": False,
         "requirements": ["Healthcare data"]}]
