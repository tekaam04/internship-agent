"""
refresh.py - get today's SimplifyJobs list into the agent in one step.

    uv run python refresh.py              # download, load, and rebuild the passage index
    uv run python refresh.py --no-index   # skip the index rebuild
    uv run python refresh.py --no-scan    # skip reading every posting (scan.py)
    uv run python refresh.py --status     # say which list is loaded, change nothing

run_agent.py calls ``ensure_fresh`` before every run, so you rarely need this
by hand: if the loaded list is older than today, it is refreshed first.

Downloads are kept in data/snapshots/<date>/ (about 2 MB each). Only the newest
``KEEP_SNAPSHOTS`` are kept; the 2026-10-31 copy in git is never removed.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
from datetime import date

import db
import sources

KEEP_SNAPSHOTS = 7
_FROZEN = "2026-10-31"   # the class-project copy kept in git


def loaded_snapshot() -> str | None:
    """loaded_snapshot - the date of the list in data/agent.db, or None if none is loaded."""
    if not db.DB_PATH.exists():
        return None
    try:
        with db.connect(readonly=True) as conn:
            row = conn.execute("SELECT MAX(snapshot) FROM listings").fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def _prune() -> list[str]:
    """_prune - delete downloads beyond the newest KEEP_SNAPSHOTS, never the frozen copy."""
    folders = sorted(p for p in sources.SNAPSHOTS.iterdir()
                     if p.is_dir() and p.name != _FROZEN)
    removed = []
    for folder in folders[:-KEEP_SNAPSHOTS]:
        shutil.rmtree(folder)
        removed.append(folder.name)
    return removed


def refresh(today: str | None = None, *, index: bool = True,
            scan_postings: bool = True) -> dict:
    """refresh - download today's list, load it, and optionally rebuild the passage index.

    Parameters:
        today (str | None): The date to save under, default today.
        scan_postings (bool): Also read every readable posting for its
            eligibility sentences (scan.py). Takes a minute or two; no model.
        index (bool): Also rebuild data/index.db. Only new passages are sent to
            Gemini for embedding, so this is cheap (a fraction of a cent).

    Returns:
        dict: ``snapshot``, ``listings`` (rows loaded), ``scanned`` (counts
        by scan status, or None), ``passages`` (or None
        when the index was skipped or failed), and ``pruned`` (old downloads
        removed).

    Raises:
        sources.SourceError: If the download fails. The loaded list is left
        as it was.
    """
    today = today or date.today().isoformat()
    sources.save_simplify_snapshot(today)
    count = db.load_listings(today)
    scanned = None
    if scan_postings:
        try:
            import scan
            scanned = dict(scan.scan())
        except Exception as error:   # the run works without a scan, as before
            print(f"Note: postings were not scanned ({str(error)[:120]}).")
    passages = None
    if index:
        try:
            import retrieval
            passages = retrieval.build_index()
        except Exception as error:   # the run works without a fresh index
            print(f"Note: the passage index was not rebuilt ({str(error)[:120]}).")
    return {"snapshot": today, "listings": count, "scanned": scanned, "passages": passages, "pruned": _prune()}


def ensure_fresh() -> str | None:
    """ensure_fresh - refresh the list if it is older than today.

    Returns:
        str | None: The date of the list now loaded, or None if none could be.

    Description:
        Used by run_agent.py before each run. If the download fails (no
        network), the run goes ahead on the list already loaded, with a note.
    """
    today = date.today().isoformat()
    loaded = loaded_snapshot()
    if loaded == today:
        return loaded
    print(f"Listings are from {loaded or 'nowhere yet'}; downloading today's list...")
    try:
        result = refresh(today)
    except sources.SourceError as error:
        print(f"Note: could not refresh ({error}). Using the list from {loaded}.")
        return loaded
    print(f"Loaded {result['listings']} listings from {today}.")
    if result["scanned"]:
        print("Postings scanned: " + ", ".join(f"{n} {k}" for k, n in result["scanned"].items()))
    return today


def main() -> None:
    parser = argparse.ArgumentParser(description="Load today's SimplifyJobs list.")
    parser.add_argument("--no-index", action="store_true", help="skip the passage index rebuild")
    parser.add_argument("--no-scan", action="store_true", help="skip the posting scan")
    parser.add_argument("--status", action="store_true", help="show the loaded list and stop")
    args = parser.parse_args()
    if args.status:
        print(f"Loaded list: {loaded_snapshot() or 'none'} (today is {date.today().isoformat()})")
        return
    try:
        result = refresh(index=not args.no_index, scan_postings=not args.no_scan)
    except sources.SourceError as error:
        raise SystemExit(f"Refresh failed: {error}")
    print(f"Loaded {result['listings']} listings from {result['snapshot']}.")
    if result["scanned"]:
        print("Postings scanned: " + ", ".join(f"{n} {k}" for k, n in result["scanned"].items()))
    if result["passages"] is not None:
        print(f"Passage index: {result['passages']} passages.")
    if result["pruned"]:
        print(f"Removed old downloads: {', '.join(result['pruned'])}")


if __name__ == "__main__":
    main()
