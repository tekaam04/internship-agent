"""
trace_query.py - search the saved traces in data/traces.db (F7).

    uv run python trace_query.py runs                  # recent runs
    uv run python trace_query.py run <run_id>          # every call in one run
    uv run python trace_query.py run <run_id> --full   # ...with inputs and outputs
    uv run python trace_query.py slowest --limit 10    # slowest calls overall
    uv run python trace_query.py by-type               # time and tokens per step type
    uv run python trace_query.py search "Point72"      # calls whose input/output mention it

A run id can be shortened to any unique prefix. ``--run-like`` limits
``slowest`` and ``by-type`` to runs whose id starts with a prefix (e.g. one
day: ``--run-like 20261128``).
"""
from __future__ import annotations
import argparse
import sqlite3
import sys

from traces import TRACE_DB


def connect() -> sqlite3.Connection:
    """connect - open the trace database read-only.

    Returns:
        sqlite3.Connection: A connection whose rows can be read by column
        name.
    """
    if not TRACE_DB.exists():
        sys.exit(f"No traces yet: {TRACE_DB} does not exist. Run the agent first.")
    conn = sqlite3.connect(f"file:{TRACE_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def show_table(rows: list, columns: list[str]) -> None:
    """show_table - print rows as aligned text columns.

    Parameters:
        rows (list): sqlite3.Row objects (or dicts) to print.
        columns (list[str]): The columns to print, in order.

    Returns:
        None: The table is printed.
    """
    cells = [[("" if row[c] is None else str(row[c])) for c in columns] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    for r in cells:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))


def cmd_runs(conn, args) -> None:
    """cmd_runs - list recent runs with their call counts and totals."""
    rows = conn.execute("""
        SELECT r.run_id, r.started_at, r.model, r.n_roles, r.wall_s,
               COUNT(c.seq) AS calls,
               SUM(c.input_tokens) AS in_tok, SUM(c.output_tokens) AS out_tok,
               substr(r.request, 1, 50) AS request
        FROM runs r LEFT JOIN calls c ON c.run_id = r.run_id
        GROUP BY r.run_id ORDER BY r.started_at DESC LIMIT ?""", (args.limit,)).fetchall()
    show_table(rows, ["run_id", "started_at", "model", "n_roles", "wall_s", "calls",
                      "in_tok", "out_tok", "request"])


def resolve_run(conn, prefix: str) -> str:
    """resolve_run - turn a run id prefix into the full run id.

    Parameters:
        conn (sqlite3.Connection): The trace database.
        prefix (str): The start of a run id.

    Returns:
        str: The single matching run id; exits with a message otherwise.
    """
    ids = [r[0] for r in conn.execute("SELECT run_id FROM runs WHERE run_id LIKE ?",
                                      (prefix + "%",))]
    if len(ids) != 1:
        sys.exit(f"{len(ids)} runs match '{prefix}'. Use a longer prefix.")
    return ids[0]


def cmd_run(conn, args) -> None:
    """cmd_run - print every call of one run in order."""
    run_id = resolve_run(conn, args.run_id)
    meta = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    print(f"Run {run_id} | {meta['model']} | {meta['wall_s']} s | {meta['n_roles']} role(s)")
    print(f"Request: {meta['request']}\nConfig: {meta['config']}\n")
    rows = conn.execute("SELECT * FROM calls WHERE run_id = ? ORDER BY seq",
                        (run_id,)).fetchall()
    show_table(rows, ["seq", "kind", "name", "step", "latency_s", "wait_s",
                      "input_tokens", "output_tokens", "cached", "error"])
    if args.full:
        for row in rows:
            print(f"\n=== {row['seq']}. {row['kind']} {row['name']} ===")
            print(f"--- input ---\n{row['input']}\n--- output ---\n{row['output']}")


def cmd_slowest(conn, args) -> None:
    """cmd_slowest - list the slowest single calls, counting wait time."""
    rows = conn.execute("""
        SELECT run_id, seq, kind, name, latency_s, wait_s,
               ROUND(COALESCE(latency_s, 0) + COALESCE(wait_s, 0), 3) AS total_s,
               input_tokens, output_tokens
        FROM calls WHERE run_id LIKE ?
        ORDER BY total_s DESC LIMIT ?""", (args.run_like + "%", args.limit)).fetchall()
    show_table(rows, ["run_id", "seq", "kind", "name", "latency_s", "wait_s", "total_s",
                      "input_tokens", "output_tokens"])


def cmd_by_type(conn, args) -> None:
    """cmd_by_type - totals and averages per step type (kind + name)."""
    rows = conn.execute("""
        SELECT kind, name, COUNT(*) AS calls,
               ROUND(SUM(latency_s), 2) AS latency_s, ROUND(AVG(latency_s), 3) AS mean_latency,
               ROUND(SUM(wait_s), 2) AS wait_s,
               SUM(input_tokens) AS in_tok, SUM(output_tokens) AS out_tok,
               SUM(cached) AS cached
        FROM calls WHERE run_id LIKE ?
        GROUP BY kind, name ORDER BY latency_s DESC""", (args.run_like + "%",)).fetchall()
    show_table(rows, ["kind", "name", "calls", "latency_s", "mean_latency", "wait_s",
                      "in_tok", "out_tok", "cached"])


def cmd_search(conn, args) -> None:
    """cmd_search - find calls whose input, output, or error contain text."""
    like = f"%{args.text}%"
    rows = conn.execute("""
        SELECT run_id, seq, kind, name, latency_s, error
        FROM calls WHERE input LIKE ? OR output LIKE ? OR error LIKE ?
        ORDER BY run_id DESC, seq LIMIT ?""", (like, like, like, args.limit)).fetchall()
    show_table(rows, ["run_id", "seq", "kind", "name", "latency_s", "error"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Search saved agent traces.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("runs"); p.add_argument("--limit", type=int, default=20)
    p = sub.add_parser("run"); p.add_argument("run_id"); p.add_argument("--full", action="store_true")
    p = sub.add_parser("slowest"); p.add_argument("--limit", type=int, default=10)
    p.add_argument("--run-like", default="")
    p = sub.add_parser("by-type"); p.add_argument("--run-like", default="")
    p = sub.add_parser("search"); p.add_argument("text"); p.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    commands = {"runs": cmd_runs, "run": cmd_run, "slowest": cmd_slowest,
                "by-type": cmd_by_type, "search": cmd_search}
    commands[args.command](connect(), args)


if __name__ == "__main__":
    main()
