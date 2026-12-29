"""
publish.py - build the public board's data file from today's postings, and publish it.

    BOARD_BUCKET=<bucket> python publish.py    # download, scan, check, and upload to S3 (the daily job)
    python publish.py --dry-run                # download, scan, and write site/board.json
    python publish.py --dry-run --reuse-scan   # the same from the scan already saved, no downloads
    python publish.py --force                  # skip the two "did too much change?" checks (also with --dry-run)

The dry run writes to this folder and contacts nothing but the job list and the
job boards. Without it, the previous board is read from the S3 bucket and the
new one goes there: first history/<date>.json, then board.json, which is the
copy the page shows.

It uses no model, needs no API key, and never reads profiles/. A failed download
or scan stops it, and a board that fails a check is not written, so the previous
board stays up. It ends by printing one JSON line with the result, and its exit
code is 0 only when the board was published.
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
BOARD_KEY = "board.json"  # its name in the bucket
CACHE_SECONDS = 300       # how long browsers and CloudFront may keep a board
CARRY_DAYS = 3            # how long a posting that stopped loading keeps its last record
FIRST_RUN_MINIMUM = 900   # postings to read when there is no previous board to compare with
ENOUGH_READ = 0.8         # of the previous board's size
ENOUGH_LABELED = 0.5      # of the previous board's share of roles with a label


class PublishError(Exception):
    """PublishError - the board can't be built, for a reason worth telling the person running it."""


def parse_board(text: str | bytes, name: str) -> dict | None:
    """parse_board - the roles of a saved board, or None if it has none.

    Raises:
        PublishError: If it is damaged. That is not a first run: treating it as
        one would drop the comparison and the carried-over roles.
    """
    try:
        roles = json.loads(text)["roles"]
        previous = {"roles": [role for role in roles if role["id"] and role["checked_on"]]}
    except (ValueError, KeyError, TypeError) as error:
        raise PublishError(f"{name} is damaged. Delete it to start again without a previous board.") from error
    return previous if previous["roles"] else None


def board_text(new: dict) -> str:
    """board_text - the board as compact JSON."""
    return json.dumps(new, ensure_ascii=False, separators=(",", ":"))


def write_board(path: Path, new: dict) -> None:
    """write_board - save the board in one step, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as f:
            f.write(board_text(new))
        os.chmod(name, 0o644)   # mkstemp makes it private; a web server must be able to read it
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


class LocalBoard:
    """LocalBoard - the board as a file on this computer (--dry-run)."""

    def __init__(self, path: Path):
        self.path = path

    def read(self) -> dict | None:
        return parse_board(self.path.read_bytes(), str(self.path)) if self.path.exists() else None

    def write(self, new: dict, day: str) -> None:
        write_board(self.path, new)


class S3Board:
    """S3Board - the board in the S3 bucket behind the public page.

    Description:
        Only a board that S3 says is not there means a first run. Any other
        answer (no permission, no such bucket, a timeout) is a PublishError.
        Its message has S3's error code and not its full text, which can
        contain the AWS account number.
    """

    def __init__(self, bucket: str, client=None):
        if client is None:
            import boto3   # here, so a dry run never loads it
            from botocore.config import Config
            client = boto3.client("s3", config=Config(connect_timeout=10, read_timeout=30,
                                                      retries={"mode": "standard", "max_attempts": 5}))
        self.bucket, self.client = bucket, client

    def _call(self, doing: str, method: str, **arguments) -> dict:
        from botocore.exceptions import BotoCoreError, ClientError
        try:
            return getattr(self.client, method)(Bucket=self.bucket, **arguments)
        except ClientError as error:
            reason = error.response.get("Error", {}).get("Code", "unknown error")
        except BotoCoreError as error:
            reason = type(error).__name__
        raise PublishError(f"S3 failed while {doing}: {reason}")

    def read(self) -> dict | None:
        # Asking for a missing file gives "access denied" to a job that may not list
        # the bucket, so look for its name first. The job may list only this name.
        listed = self._call("looking for the previous board", "list_objects_v2", Prefix=BOARD_KEY, MaxKeys=1)
        if not any(item["Key"] == BOARD_KEY for item in listed.get("Contents", [])):
            return None
        body = self._call("reading the previous board", "get_object", Key=BOARD_KEY)["Body"]
        try:
            text = body.read()
        except Exception as error:   # the connection dropped partway
            raise PublishError(f"S3 failed while reading the previous board: {type(error).__name__}") from None
        return parse_board(text, BOARD_KEY)

    def write(self, new: dict, day: str) -> None:
        """write - save the day's copy, then replace the board the page shows."""
        file = {"Body": board_text(new).encode(), "ContentType": "application/json"}
        self._call("saving the day's copy", "put_object", Key=f"history/{day}.json", **file)
        self._call("publishing the board", "put_object", Key=BOARD_KEY,
                   CacheControl=f"public, max-age={CACHE_SECONDS}", **file)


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


def run(store: LocalBoard | S3Board, *, reuse_scan: bool = False, force: bool = False) -> dict:
    """run - build the board, check it, and save it in ``store``.

    Returns:
        dict: The result line: ``result`` ("published" or "blocked"), ``date``
        (the day of the scan), the counts, and ``problems``. A blocked board is not written.

    Raises:
        PublishError, sources.SourceError: If there is nothing to build from.
    """
    previous = store.read()   # first, so a damaged or unreachable board is reported before the download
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
    day = max(row["checked_on"] for row in rows)
    if not found:
        store.write(new, day)
    return {"result": "blocked" if found else "published", "date": day,
            "open": new["counts"]["open"], **seen, "problems": found}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and publish the public internship board.")
    parser.add_argument("--dry-run", action="store_true", help="write site/board.json here instead of publishing")
    parser.add_argument("--reuse-scan", action="store_true",
                        help="use the scan already saved (scan.py or refresh.py) instead of downloading again")
    parser.add_argument("--force", action="store_true",
                        help="skip the checks for too few postings or too few labels, when the drop is real")
    args = parser.parse_args(argv)
    bucket = os.environ.get("BOARD_BUCKET")
    if not args.dry_run and args.reuse_scan:
        parser.error("--reuse-scan only works with --dry-run: a published board needs a fresh scan")
    if not args.dry_run and not bucket:
        parser.error("set BOARD_BUCKET to the bucket to publish to, or use --dry-run")
    started = time.perf_counter()
    try:
        result = run(LocalBoard(BOARD_PATH) if args.dry_run else S3Board(bucket), reuse_scan=args.reuse_scan, force=args.force)
    except (PublishError, sources.SourceError) as error:
        result = {"result": "failed", "date": date.today().isoformat(), "problems": [str(error)]}
    result["seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps(result))
    return 0 if result["result"] == "published" else 1


if __name__ == "__main__":
    sys.exit(main())
