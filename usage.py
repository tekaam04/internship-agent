"""
usage.py - a ledger of every billed Gemini call, and a report of what you spent.

Every real (not cached) model or embedding call is recorded in
``data/usage.db`` with its tokens and list-price cost, whichever script made
it: the agent, memory summaries, or the index build.

    uv run python usage.py                # today, last 7 days, this month, all time
    uv run python usage.py --days 30      # one line per day for the last 30 days
    uv run python usage.py --by-model     # totals per model

Set ``USAGE_MONTHLY_BUDGET`` (USD) in .env to get a warning at 80% of it and to
stop new agent runs once this calendar month's spend reaches it.

The cost is computed from list prices in ``pricing.py``, so it is an estimate:
Google's billing page is the final word (taxes, credits, and price changes are
not included).
"""
from __future__ import annotations

import argparse
import os
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

from pricing import PRICE_SOURCE, cost_usd

USAGE_DB = Path(__file__).parent / "data" / "usage.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    at TEXT,              -- local time, ISO format
    day TEXT,             -- local date, YYYY-MM-DD
    source TEXT,          -- always "live" (kept for older ledgers)
    kind TEXT,            -- "generate" or "embed"
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,   -- visible answer tokens
    thinking_tokens INTEGER, -- billed at the output price
    estimated INTEGER,       -- 1 if token counts were estimated, not reported
    cost_usd REAL            -- NULL if the model has no listed price
);
CREATE INDEX IF NOT EXISTS calls_day ON calls(day);
"""


def _connect() -> sqlite3.Connection:
    USAGE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(USAGE_DB)
    conn.executescript(SCHEMA)
    return conn


def record(model: str, input_tokens: int | None, output_tokens: int | None,
           thinking_tokens: int | None = None, *, kind: str = "generate",
           estimated: bool = False) -> float | None:
    """record - add one billed call to the ledger.

    Parameters:
        model (str): The Gemini model name.
        input_tokens (int | None): Prompt tokens.
        output_tokens (int | None): Visible output tokens.
        thinking_tokens (int | None): Thinking tokens (billed as output).
        kind (str): "generate" or "embed".
        estimated (bool): True when the API did not report token counts.

    Returns:
        float | None: This call's list-price cost in USD.

    Description:
        A failure to write the ledger is printed, never
        raised, so it cannot break a run.
    """
    cost = cost_usd(model, input_tokens, (output_tokens or 0) + (thinking_tokens or 0))
    now = datetime.now()
    try:
        with _connect() as conn:
            conn.execute("INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                now.isoformat(timespec="seconds"), now.date().isoformat(),
                "live", kind, model, input_tokens,
                output_tokens, thinking_tokens, int(estimated), cost))
        conn.close()
    except sqlite3.Error as error:
        print(f"usage: could not record a call in {USAGE_DB.name}: {error}")
    return cost


def totals(since: str | None = None, until: str | None = None) -> dict:
    """totals - sum the ledger between two local times.

    Parameters:
        since (str | None): ISO date or time to start from (inclusive).
        until (str | None): ISO date or time to stop before.

    Returns:
        dict: ``calls``, ``input_tokens``, ``output_tokens`` (thinking
        included), ``cost_usd``, and ``unpriced`` (calls with no listed price).
    """
    where, args = [], []
    if since:
        where.append("at >= ?"); args.append(since)
    if until:
        where.append("at < ?"); args.append(until)
    sql = ("SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), "
           "COALESCE(SUM(COALESCE(output_tokens, 0) + COALESCE(thinking_tokens, 0)), 0), "
           "COALESCE(SUM(cost_usd), 0), SUM(cost_usd IS NULL) FROM calls")
    if where:
        sql += " WHERE " + " AND ".join(where)
    if not USAGE_DB.exists():
        return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "unpriced": 0}
    with _connect() as conn:
        n, tin, tout, cost, unpriced = conn.execute(sql, args).fetchone()
    conn.close()
    return {"calls": n, "input_tokens": tin, "output_tokens": tout,
            "cost_usd": cost, "unpriced": unpriced or 0}


def month_start() -> str:
    """month_start - the first day of this calendar month, YYYY-MM-DD."""
    return date.today().replace(day=1).isoformat()


def monthly_budget() -> float | None:
    """monthly_budget - ``USAGE_MONTHLY_BUDGET`` in USD, or None if unset or invalid."""
    value = os.environ.get("USAGE_MONTHLY_BUDGET", "").strip()
    try:
        return float(value) if value else None
    except ValueError:
        print(f"usage: USAGE_MONTHLY_BUDGET={value!r} is not a number; ignoring it")
        return None


def budget_status() -> tuple[float, float | None]:
    """budget_status - this month's spend (all sources) and the budget, if set."""
    return totals(since=month_start())["cost_usd"], monthly_budget()


def _money(value: float) -> str:
    return f"${value:.4f}" if value < 1 else f"${value:.2f}"


def _row(label: str, t: dict) -> str:
    extra = f"  ({t['unpriced']} calls with no listed price)" if t["unpriced"] else ""
    return (f"{label:<14} {t['calls']:>6} calls  {t['input_tokens']:>11,} in  "
            f"{t['output_tokens']:>10,} out  {_money(t['cost_usd']):>9}{extra}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Show what Gemini calls have cost.")
    parser.add_argument("--days", type=int, help="one line per day for the last N days")
    parser.add_argument("--by-model", action="store_true", help="totals per model and source")
    args = parser.parse_args()
    if not USAGE_DB.exists():
        raise SystemExit("No usage yet: run the agent first.")

    today = date.today()
    if args.days:
        for back in range(args.days - 1, -1, -1):
            day = today - timedelta(days=back)
            print(_row(day.isoformat(), totals(day.isoformat(), (day + timedelta(days=1)).isoformat())))
    elif args.by_model:
        with _connect() as conn:
            rows = conn.execute("SELECT model, COUNT(*), SUM(input_tokens), "
                                "SUM(COALESCE(output_tokens,0) + COALESCE(thinking_tokens,0)), "
                                "SUM(cost_usd) FROM calls GROUP BY 1 ORDER BY 5 DESC").fetchall()
        for model, n, tin, tout, cost in rows:
            print(f"{model:<24} {n:>6} calls  {tin or 0:>11,} in  "
                  f"{tout or 0:>10,} out  {_money(cost or 0):>9}")
    else:
        print(_row("Today", totals(today.isoformat())))
        print(_row("Last 7 days", totals((today - timedelta(days=6)).isoformat())))
        print(_row("This month", totals(month_start())))
        print(_row("All time", totals()))
        spent, budget = budget_status()
        if budget:
            print(f"Monthly budget: {_money(spent)} of {_money(budget)} ({spent / budget:.0%})")
    print(f"\nEstimate at list price ({PRICE_SOURCE}). Google's billing page is final.")


if __name__ == "__main__":
    main()
