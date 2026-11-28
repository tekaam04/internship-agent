"""
traces.py - store every model and tool call of every run in SQLite (F7).

Each run gets one row in ``runs`` and one row per call in ``calls``, in
the order the calls happened. A call row holds its input (the prompt or the
tool arguments), its output (the reply or the tool results), latency, wait
time, and token counts. A field the source does not report, such as tokens
for a tool call, stays NULL. Secrets are removed before anything is saved
(see ``redact``).

The database is ``data/traces.db``, separate from ``data/agent.db``, so
rebuilding the listings never deletes traces. ``trace_query.py`` searches it.
"""
from __future__ import annotations
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

TRACE_DB = Path(__file__).parent / "data" / "traces.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT,
    request TEXT,
    model TEXT,
    config TEXT,
    n_roles INTEGER,
    failed_sources TEXT,
    wall_s REAL
);
CREATE TABLE IF NOT EXISTS calls (
    run_id TEXT,
    seq INTEGER,
    kind TEXT,
    name TEXT,
    step INTEGER,
    input TEXT,
    output TEXT,
    error TEXT,
    latency_s REAL,
    wait_s REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cached INTEGER,
    model TEXT,
    PRIMARY KEY (run_id, seq)
);
"""

# Google API keys start with "AIza" and have 39 characters; newer keys may be
# longer, so the key actually in use is also removed by value.
_API_KEY = re.compile(r"AIza[0-9A-Za-z_\-]{30,}")
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def redact(text: str) -> str:
    """redact - remove secrets and email addresses from text.

    Parameters:
        text (str): Any text that may be stored in a trace.

    Returns:
        str: The text with the configured API key, anything shaped like a
        Google API key, and email addresses replaced by placeholders.

    Description:
        The agent never needs these values in a trace, and traces may be
        committed as evaluation evidence, so they are removed before saving.
        Emails are removed because contact data is personal even when the
        evaluation profiles are synthetic.
    """
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        text = text.replace(key, "[REDACTED_KEY]")
    text = _API_KEY.sub("[REDACTED_KEY]", text)
    return _EMAIL.sub("[REDACTED_EMAIL]", text)


def redact_value(value):
    """redact_value - apply ``redact`` to every string inside a JSON value.

    Parameters:
        value: A string, number, list, dict, or None.

    Returns:
        The same structure with every string passed through ``redact``.
    """
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    return value


def ordered_calls(trace: dict) -> list[dict]:
    """ordered_calls - merge model and tool calls into one list in run order.

    Parameters:
        trace (dict): ``{"tool_calls", "llm_calls"}`` from ``graph.run``.

    Returns:
        list[dict]: One dict per call with ``kind`` ("llm" or "tool"),
        ``name``, ``step``, ``input``, ``output``, ``error``, timing, tokens,
        ``cached``, and ``model``.

    Description:
        A model call records ``step`` = the number of tools that had run
        before it, and a tool call records its own step number (from 1).
        So the model call that saw k tool results comes right after tool k:
        sorting model calls by 2k and tool calls by 2s - 1 restores the real
        order. Python's sort is stable, so calls with the same step keep
        their original order.
    """
    rows = []
    for call in trace.get("llm_calls") or []:
        rows.append((2 * call.get("step", 0), {
            "kind": "llm", "name": call.get("node", "agent"), "step": call.get("step", 0),
            "input": call.get("prompt"), "output": call.get("output"),
            "error": call.get("error"), "latency_s": call.get("latency_s"),
            "wait_s": call.get("wait_s"), "input_tokens": call.get("input_tokens"),
            "output_tokens": call.get("output_tokens"), "cached": call.get("cached"),
            "model": call.get("model")}))
    for record in trace.get("tool_calls") or []:
        rows.append((2 * record["step"] - 1, {
            "kind": "tool", "name": record["tool"], "step": record["step"],
            "input": json.dumps(record.get("arguments"), ensure_ascii=False),
            "output": json.dumps(record.get("results"), ensure_ascii=False),
            "error": record.get("error"), "latency_s": record.get("latency_s"),
            "wait_s": None, "input_tokens": None, "output_tokens": None,
            "cached": None, "model": None}))
    rows.sort(key=lambda pair: pair[0])
    return [row for _, row in rows]


def save_run(run_id: str, request: str, model: str, config: dict, result: dict,
             trace: dict, wall_s: float) -> None:
    """save_run - write one run and all of its calls to ``data/traces.db``.

    Parameters:
        run_id (str): A unique id for the run.
        request (str): The student's request.
        model (str): The model name used for the run.
        config (dict): The run's feature switches.
        result (dict): The run's result.
        trace (dict): The run's trace (already redacted by ``graph.run``).
        wall_s (float): Wall-clock seconds for the whole run.

    Returns:
        None: The rows are committed to the database.
    """
    TRACE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(TRACE_DB)
    conn.executescript(SCHEMA)
    with conn:
        conn.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
            run_id, datetime.now(timezone.utc).isoformat(timespec="seconds"),
            redact(request), model, json.dumps(config), len(result.get("roles") or []),
            redact(json.dumps(result.get("failed_sources") or [])), round(wall_s, 3)))
        conn.executemany(
            "INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(run_id, seq, c["kind"], c["name"], c["step"], c["input"], c["output"],
              c["error"], c["latency_s"], c["wait_s"], c["input_tokens"],
              c["output_tokens"], None if c["cached"] is None else int(c["cached"]),
              c["model"])
             for seq, c in enumerate(ordered_calls(trace), start=1)])
    conn.close()
