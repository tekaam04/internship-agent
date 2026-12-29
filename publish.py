"""
publish.py - build the public board's data file from today's postings.

    python publish.py --dry-run                # download, scan, and write site/board.json
    python publish.py --dry-run --reuse-scan   # the same from the scan already saved, no downloads
    python publish.py --dry-run --force        # skip the two "did too much change?" checks

Only the dry run exists so far. It writes to this folder and contacts nothing
but the job list and the job boards.

It uses no model, needs no API key, and never reads profiles/. A failed download
or scan stops it, and a board that fails a check is not written, so the previous
board stays up. It ends by printing one JSON line with the result.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import board
import db
import scan
import sources

BOARD_PATH = Path(__file__).parent / "site" / "board.json"
CARRY_DAYS = 3            # how long a posting that stopped loading keeps its last record
FIRST_RUN_MINIMUM = 900   # postings to read when there is no previous board to compare with
ENOUGH_READ = 0.8         # of the previous board's size
ENOUGH_LABELED = 0.5      # of the previous board's share of roles with a label


class PublishError(Exception):
    """PublishError - the board can't be built, for a reason worth telling the person running it."""


def read_board(path: Path) -> dict | None:
    """read_board - the previous board, or None on the first run.

    Raises:
        PublishError: If the file is there but damaged. That is not a first run:
        treating it as one would drop the comparison and the carried-over roles.
    """
    if not path.exists():
        return None
    try:
        roles = json.loads(path.read_text())["roles"]
        previous = {"roles": [role for role in roles if role["id"] and role["checked_on"]]}
    except (ValueError, KeyError, TypeError) as error:
        raise PublishError(f"{path} is damaged. Delete it to start again without a previous board.") from error
    return previous if previous["roles"] else None


def write_board(path: Path, new: dict) -> None:
    """write_board - save the board in one step, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as f:
            json.dump(new, f, ensure_ascii=False, separators=(",", ":"))
        os.chmod(name, 0o644)   # mkstemp makes it private; a web server must be able to read it
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _days(earlier: str, later: str) -> int:
    """_days - whole days between two YYYY-MM-DD dates."""
    return (date.fromisoformat(later) - date.fromisoformat(earlier)).days


def scanned_rows() -> list:
    """scanned_rows - every posting in the saved scan, with its link and how the scan ended."""
    with db.connect() as conn:   # read-write, so the tables exist in a new database
        return conn.execute("SELECT l.id, l.company, l.url, l.ats, f.status, f.checked_on FROM listings l "
                            "JOIN posting_facts f ON f.listing_id = l.id WHERE l.active = 1").fetchall()


def build(rows: list, previous: dict | None, now: datetime | None = None) -> tuple[dict, dict]:
    """build - the new board, from the scan and the previous board.

    Parameters:
        rows (list): From ``scanned_rows``.
        previous (dict | None): The last board, for postings that failed to load.
        now (datetime | None): When the postings were read, or None to use the
            end of the scan's day (a scan reused later is not news from today).

    Returns:
        tuple[dict, dict]: The board, and how many postings of each kind there were.

    Description:
        A closed posting is left out, and so is one on a blocked job board. One that could not be read keeps its
        previous record, with the older date, if that was checked within
        CARRY_DAYS; otherwise it is left out too. When a site is down the scan
        falls back on an older saved copy. Such a role is dated by its copy,
        counted as carried over, and held to the same limit.
    """
    scanned_on = max(row["checked_on"] for row in rows)
    old = {role["id"]: role for role in (previous or {}).get("roles", [])}
    roles, seen = [], Counter(closed=0, blocked=0, errors=0, read_today=0, carried_over=0)
    for row in rows:
        if row["status"] == "closed":
            seen["closed"] += 1
            continue
        role = None
        if row["status"] == "ok":
            try:
                posting = sources.fetch_posting(row["url"], row["company"], row["ats"], cache_only=True)
                if board.blocked(posting):
                    seen["blocked"] += 1
                    continue
                # Never later than the scan: a copy fetched since then was not part of it.
                copied = sources.saved_on(posting["api_url"])
                day = min(copied.isoformat(), scanned_on) if copied else scanned_on
                role = board.record(row["id"], row["url"], posting, day)
            except Exception as error:   # one odd posting must not stop the others
                print(f"Note: {row['id']} could not be built ({type(error).__name__}: {str(error)[:120]}).",
                      file=sys.stderr)
        # A copy from yesterday can still be under 24 hours old; an older one means the site was down.
        if role and _days(role["checked_on"], scanned_on) <= 1:
            seen["read_today"] += 1
            roles.append(role)
            continue
        seen["errors"] += 1
        kept = max(filter(None, (role, old.get(row["id"]))), key=lambda r: r["checked_on"], default=None)
        if kept and _days(kept["checked_on"], scanned_on) <= CARRY_DAYS:
            seen["carried_over"] += 1
            roles.append(kept)
    if now is None:
        now = min(datetime.now(timezone.utc), datetime.fromisoformat(f"{scanned_on}T23:59:59").astimezone())
    roles.sort(key=lambda r: (r["company"].lower(), r["title"].lower(), r["id"]))
    new = {"generated_at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "counts": {"open": len(roles), "read_today": seen["read_today"],
                      "carried_over": seen["carried_over"], "errors": seen["errors"]},
           "roles": roles}
    return new, dict(seen)


def _labeled_share(roles: list[dict]) -> float:
    """_labeled_share - the share of roles with at least one label."""
    return sum(bool(role["labels"]) for role in roles) / len(roles) if roles else 0.0


def _valid(role: dict) -> bool:
    """_valid - whether a role has an id, company, title, and a web link."""
    if not all(isinstance(role.get(key), str) and role[key].strip() for key in ("id", "company", "title", "url")):
        return False
    try:
        link = urlsplit(role["url"])
        return link.scheme in ("http", "https") and bool(link.hostname)
    except ValueError:
        return False


def problems(new: dict, previous: dict | None, force: bool = False) -> list[str]:
    """problems - the reasons not to publish this board (empty when it is fine).

    ``force`` skips the first two checks, for a drop someone has looked at and
    knows is real. Invalid roles are never published.
    """
    found, read = [], new["counts"]["read_today"]
    if not force:
        needed = ENOUGH_READ * len(previous["roles"]) if previous else FIRST_RUN_MINIMUM
        if read < needed:
            found.append(f"only {read} postings were read; at least {needed:.0f} were expected")
        if previous:
            share, before = _labeled_share(new["roles"]), _labeled_share(previous["roles"])
            if share < ENOUGH_LABELED * before:
                found.append(f"only {share:.0%} of roles have a label; the previous board had {before:.0%}")
    invalid = [str(role.get("id")) for role in new["roles"] if not _valid(role)]
    if invalid:
        found.append(f"{len(invalid)} roles lack an id, company, title, or web link: {', '.join(invalid[:5])}")
    return found


def run(path: Path, *, reuse_scan: bool = False, force: bool = False) -> dict:
    """run - build the board, check it, and write it to ``path``.

    Returns:
        dict: The result line: ``result`` ("published" or "blocked"), ``date``,
        the counts, and ``problems``. A blocked board is not written.

    Raises:
        PublishError, sources.SourceError: If there is nothing to build from.
    """
    previous = read_board(path)   # first, so a damaged file is reported before the download
    if not reuse_scan:
        today = date.today().isoformat()
        sources.save_simplify_snapshot(today, retry_unreachable=True)
        db.load_listings(today)
        scan.scan()
    rows = scanned_rows()
    if not rows:
        raise PublishError("no scan is saved. Run again without --reuse-scan." if reuse_scan
                           else "the scan found no postings to read.")
    new, seen = build(rows, previous, None if reuse_scan else datetime.now(timezone.utc))
    found = problems(new, previous, force)
    if not found:
        write_board(path, new)
    return {"result": "blocked" if found else "published", "date": new["generated_at"][:10],
            "open": new["counts"]["open"], **seen, "problems": found}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the public internship board.")
    parser.add_argument("--dry-run", action="store_true", help="write site/board.json here instead of publishing")
    parser.add_argument("--reuse-scan", action="store_true",
                        help="use the scan already saved (scan.py or refresh.py) instead of downloading again")
    parser.add_argument("--force", action="store_true",
                        help="skip the checks for too few postings or too few labels, when the drop is real")
    args = parser.parse_args(argv)
    if not args.dry_run:
        print("Publishing is not built yet. Use --dry-run to write site/board.json.", file=sys.stderr)
        return 2
    started = time.perf_counter()
    try:
        result = run(BOARD_PATH, reuse_scan=args.reuse_scan, force=args.force)
    except (PublishError, sources.SourceError) as error:
        result = {"result": "failed", "date": date.today().isoformat(), "problems": [str(error)]}
    result["seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps(result))
    return 0 if result["result"] == "published" else 1


if __name__ == "__main__":
    sys.exit(main())
