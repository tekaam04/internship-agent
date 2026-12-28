"""
scan.py - read every readable posting once a day and save who may apply.

    uv run python scan.py            # scan today's active Greenhouse/Lever/Ashby listings
    uv run python scan.py --status   # how many are saved, and what they say about sponsorship

The SimplifyJobs list leaves sponsorship blank ("Other") for almost every
role, so the only place to learn it is the posting itself. refresh.py runs
this after loading a new list: each active listing on a readable board
(sources.READABLE_ATS) is fetched, and its eligibility sentences (sponsorship,
visa, citizenship, graduation, degree), its deadline, and whether it was
closed are stored in the ``posting_facts`` table of data/agent.db.

No model is called, so a scan costs nothing but time. Fetches go through the
24-hour HTTP cache, so a second scan the same day reads saved copies.

constraints.py then checks every listing against this stored text, not only
the few postings the agent opens in a run (see ``stored_postings``).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import db
from sources import READABLE_ATS, SourceError, fetch_posting

WORKERS = 8


def _scan_one(row) -> tuple:
    """_scan_one - fetch one posting and return its posting_facts row.

    Never raises: any failure becomes an "error" row, so one bad posting
    cannot stop the scan of the others.
    """
    from tools import eligibility_sentences   # tools imports db; avoid a cycle at load time
    today = date.today().isoformat()
    try:
        job = fetch_posting(row["url"], row["company"], row["ats"])
        deadline = job.get("deadline")
        return (row["id"], today, "ok", json.dumps(eligibility_sentences(job["description"])),
                str(deadline) if deadline else None, None)
    except SourceError as error:
        status = "closed" if error.status == 404 else "error"
        return (row["id"], today, status, "[]", None, str(error)[:200])
    except Exception as error:   # e.g. a board answered in a shape we don't expect
        return (row["id"], today, "error", "[]", None, f"{type(error).__name__}: {error}"[:200])


def scan(workers: int = WORKERS) -> Counter:
    """scan - fetch every active readable posting and store what it says.

    Parameters:
        workers (int): Postings fetched at the same time.

    Returns:
        Counter: How many postings ended "ok", "closed", or "error".

    Description:
        The table is replaced, so it always matches the loaded list. A
        posting that fails to load ("error") counts as not scanned; one the
        board says is gone ("closed") is left out of search results.
    """
    marks = ", ".join("?" * len(READABLE_ATS))
    with db.connect(readonly=True) as conn:
        rows = conn.execute(f"SELECT id, company, url, ats FROM listings "
                            f"WHERE active = 1 AND ats IN ({marks})", READABLE_ATS).fetchall()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        facts = list(pool.map(_scan_one, rows))
    with db.connect() as conn:
        conn.execute("DELETE FROM posting_facts")
        conn.executemany("INSERT INTO posting_facts VALUES (?, ?, ?, ?, ?, ?)", facts)
    return Counter(f[2] for f in facts)


def stored_postings(ids: list[str]) -> dict[str, dict]:
    """stored_postings - the scanned facts for some listings.

    Parameters:
        ids (list[str]): Listing ids.

    Returns:
        dict[str, dict]: By id, for scanned listings only: ``status``
        ("ok", "closed", or "error"), ``text`` (the eligibility sentences
        joined, or None), and ``deadline``.
    """
    if not ids:
        return {}
    marks = ", ".join("?" * len(ids))
    try:
        with db.connect(readonly=True) as conn:
            rows = conn.execute(f"SELECT * FROM posting_facts WHERE listing_id IN ({marks})",
                                list(ids)).fetchall()
    except Exception:   # no table yet (never scanned): behave as before
        return {}
    return {r["listing_id"]: {"status": r["status"],
                              "text": "\n".join(json.loads(r["eligibility_text"])) or None,
                              "deadline": r["deadline"]}
            for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan readable postings for eligibility.")
    parser.add_argument("--status", action="store_true", help="summarize the saved scan")
    args = parser.parse_args()
    if not args.status:
        started = time.perf_counter()
        counts = scan()
        print(f"Scanned {sum(counts.values())} postings in {time.perf_counter() - started:.0f} s: "
              + ", ".join(f"{n} {k}" for k, n in counts.most_common()))
    from constraints import check_sponsorship
    with db.connect(readonly=True) as conn:
        rows = conn.execute("SELECT l.*, f.status AS scan_status, f.eligibility_text "
                            "FROM listings l JOIN posting_facts f ON f.listing_id = l.id").fetchall()
    verdicts = Counter()
    for row in rows:
        if row["scan_status"] != "ok":
            verdicts[row["scan_status"]] += 1
            continue
        text = "\n".join(json.loads(row["eligibility_text"])) or None
        verdicts[check_sponsorship({"needs_sponsorship": True}, dict(row), text)["status"]] += 1
    print("Sponsorship in scanned postings: "
          + ", ".join(f"{n} {k}" for k, n in verdicts.most_common()))


if __name__ == "__main__":
    main()
