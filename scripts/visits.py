"""
visits.py - add up the public board's anonymous visitor counts.

    scripts/deploy.sh visits            # downloads the logs, then runs this
    python3 scripts/visits.py <folder>  # the same for logs already in a folder

The page asks for count.txt?visit=first (a browser's first visit that week),
?visit=again, or ?open=<role id>, with &from=<group> when the visitor used a
group's link. CloudFront's log has a line for each, without the IP address. Days
and weeks are New York's. The totals are estimates: a phone and a laptop are two
visitors, and some blockers and bots are missed.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, unquote
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
WEEKS, DAYS, POSTINGS = 12, 14, 10   # how many rows to show


def read_logs(folder: Path) -> list[dict]:
    """read_logs - every log line under a folder. Lines that are not JSON are skipped."""
    lines = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name == "board.json":
            continue
        data = path.read_bytes()
        text = (gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data).decode("utf-8", "replace")
        for line in text.splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                lines.append(entry)
    return lines


def events(lines: list[dict]) -> list[tuple]:
    """events - (New York time, kind, posting id, group) for each count.

    ``kind`` is "first", "again", or "open". Other requests are ignored.
    """
    found = []
    for line in lines:
        if line.get("cs-uri-stem") != "/count.txt":
            continue
        query = str(line.get("cs-uri-query") or "")
        asked = {key: values[0] for key, values in parse_qs(query if "=" in query else unquote(query)).items()}
        # Anyone can send a request: keep only what the page itself could have sent.
        if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,80}", asked.get(key, "x")) for key in ("open", "from")):
            continue
        kind = "open" if asked.get("open") else asked.get("visit")
        if kind not in ("first", "again", "open"):
            continue
        try:
            when = datetime.fromisoformat(f"{line['date']}T{line['time']}").replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        found.append((when.astimezone(NEW_YORK), kind, asked.get("open"), asked.get("from") or "(no group link)"))
    return found


def _table(title: str, rows: dict[str, Counter], columns: dict[str, tuple]) -> list[str]:
    """_table - lines for one table; ``columns`` maps a heading to the kinds it adds up."""
    width = max(len(title), *(len(name) for name in rows))
    lines = [title.ljust(width) + "".join(f"{heading:>17}" for heading in columns)]
    for name, counts in rows.items():
        lines.append(name.ljust(width) + "".join(f"{sum(counts[k] for k in kinds):>17,}" for kinds in columns.values()))
    return lines + [""]


def report(found: list[tuple], names: dict[str, str]) -> str:
    """report - the totals as text. ``names`` maps a posting id to its title and company."""
    if not found:
        return "No visits are logged yet. After the first setup, logs can take up to 12 hours to start."
    weeks, days, groups, opened = {}, {}, {}, Counter()
    for when, kind, posting, group in sorted(found, key=lambda event: event[0]):
        year, week, _ = when.isocalendar()
        for table, key in ((weeks, f"{year}-W{week:02}"), (days, f"{when:%a %b %d}"), (groups, group)):
            table.setdefault(key, Counter())[kind] += 1
        if kind == "open":
            opened[posting] += 1
    visits, opens = {"visits": ("first", "again")}, {"postings opened": ("open",)}
    lines = _table("Week", dict(list(weeks.items())[-WEEKS:]), {"visitors": ("first",), **visits, **opens})
    lines += _table("Day", dict(list(days.items())[-DAYS:]), {**visits, **opens})
    lines += _table("Came from", dict(sorted(groups.items(), key=lambda g: -sum(g[1].values()))), {**visits, **opens})
    if opened:
        lines += ["Opened most"] + [f"{n:>5}  {names.get(posting, posting)}" for posting, n in opened.most_common(POSTINGS)] + [""]
    return "\n".join(lines + ["These are estimates. A person on a phone and a laptop counts as two visitors."])


def main() -> int:
    if len(sys.argv) != 2:
        print("Use: python3 scripts/visits.py <folder of logs>", file=sys.stderr)
        return 2
    folder = Path(sys.argv[1])
    try:
        roles = json.loads((folder / "board.json").read_text())["roles"]
        names = {role["id"]: f"{role['title']}, {role['company']}" for role in roles}
    except (OSError, ValueError, KeyError):
        names = {}   # the counts still work, with ids in place of names
    print(report(events(read_logs(folder)), names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
