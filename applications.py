"""
applications.py - what you decided about a role: saved, applied, or not interested.

    set_status("<listing id>", "applied")   # today's date is stored with it
    clear_status("<listing id>")            # undo

Statuses are in the ``applications`` table of data/agent.db. Loading a new list
replaces only the ``listings`` table, so statuses survive every refresh.

A status belongs to a role, not to one listing. SimplifyJobs keeps a listing's
id from day to day, so the id finds it again. Companies also post one role
several times (once per city, or again later), so a listing with the same
company, title, and degrees (``tools.duplicate_key``, the rule search uses to
merge duplicates) has the same status. The company, title, and link are copied
into the row, because a listing can disappear from the list after you applied.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date

import db

STATUSES = ("saved", "applied", "not_interested")
# Roles with these statuses are left out of new searches.
HIDDEN = ("applied", "not_interested")


def _key(row) -> tuple:
    """_key - what makes two listings the same role (see tools.duplicate_key)."""
    from tools import duplicate_key   # tools imports this module; avoid a cycle at load time
    return duplicate_key(row["company"], row["title"], row["degrees"])


def _rows() -> list[dict]:
    """_rows - every stored status, newest first ([] if nothing was ever stored)."""
    try:
        with db.connect(readonly=True) as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM applications ORDER BY set_on DESC, rowid DESC")]
    except sqlite3.OperationalError as error:   # an older database without the table
        if "no such table" in str(error) or not db.DB_PATH.exists():
            return []
        raise


def _find(listing_id: str) -> dict | None:
    """_find - the listing, or the stored copy of one no longer in the list."""
    row = db.listing_rows([listing_id]).get(listing_id)
    if row is not None:
        return dict(row)
    return next((r for r in _rows() if r["listing_id"] == listing_id), None)


def _delete(conn: sqlite3.Connection, listing_id: str, role: dict | None) -> int:
    """_delete - remove the status of a role, whichever of its listings it was set on."""
    ids = [r["listing_id"] for r in conn.execute("SELECT * FROM applications").fetchall()
           if r["listing_id"] == listing_id or (role and _key(r) == _key(role))]
    conn.executemany("DELETE FROM applications WHERE listing_id = ?", [(i,) for i in ids])
    return len(ids)


def set_status(listing_id: str, status: str, on: str | None = None) -> dict:
    """set_status - mark a role, replacing any status it had.

    Parameters:
        listing_id (str): Any listing of the role.
        status (str): One of ``STATUSES``.
        on (str | None): The date to store, default today.

    Returns:
        dict: ``status`` and ``set_on``.

    Raises:
        ValueError: If the status is not one of ``STATUSES``.
        KeyError: If no such listing is known.
    """
    if status not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    role = _find(listing_id)
    if role is None:
        raise KeyError(listing_id)
    on = on or date.today().isoformat()
    with db.connect() as conn:
        _delete(conn, listing_id, role)
        conn.execute("INSERT INTO applications (listing_id, status, set_on, company, title, "
                     "degrees, locations, url) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (listing_id, status, on, role["company"], role["title"], role["degrees"],
                      role["locations"], role["url"]))
    return {"status": status, "set_on": on}


def clear_status(listing_id: str) -> bool:
    """clear_status - undo: forget a role's status. Returns whether there was one."""
    role = _find(listing_id)
    with db.connect() as conn:
        return _delete(conn, listing_id, role) > 0


def statuses_for(listings: list) -> dict[str, dict]:
    """statuses_for - the status of each listing that has one.

    Parameters:
        listings (list): Listings rows (``id``, ``company``, ``title``, ``degrees``).

    Returns:
        dict[str, dict]: ``{"status", "set_on"}`` by listing id.
    """
    stored = _rows()
    if not stored:
        return {}
    by_id = {r["listing_id"]: r for r in stored}
    by_key = {_key(r): r for r in stored}
    found = {}
    for listing in listings:
        row = by_id.get(listing["id"]) or by_key.get(_key(listing))
        if row:
            found[listing["id"]] = {"status": row["status"], "set_on": row["set_on"]}
    return found


def statuses_by_id(ids: list[str]) -> dict[str, dict]:
    """statuses_by_id - ``statuses_for`` from ids; a listing gone from the list matches by id."""
    found = {r["listing_id"]: {"status": r["status"], "set_on": r["set_on"]}
             for r in _rows() if r["listing_id"] in set(ids)}
    return {**found, **statuses_for(list(db.listing_rows(ids).values()))}


def all_applications() -> list[dict]:
    """all_applications - every role with a status, newest first, for the web page.

    Returns:
        list[dict]: ``listing_id``, ``status``, ``set_on``, ``company``,
        ``title``, ``locations`` (a list), ``url``, ``deadline`` (as the last
        scan stored it, or None), and ``open``: True or False from the loaded
        list, None when the listing is no longer in it.
    """
    from scan import stored_postings

    rows = _rows()
    ids = [r["listing_id"] for r in rows]
    listed, scanned = db.listing_rows(ids), stored_postings(ids)
    return [{**{k: r[k] for k in ("listing_id", "status", "set_on", "company", "title", "url")},
             "locations": json.loads(r["locations"] or "[]"),
             "deadline": scanned.get(r["listing_id"], {}).get("deadline"),
             "open": bool(listed[r["listing_id"]]["active"]) if r["listing_id"] in listed else None}
            for r in rows]
