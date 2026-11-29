"""
memory.py - long-term memory for one student, kept in SQLite (F2).

    from memory import Memory
    mem = Memory()                                    # data/memory.db
    mem.remember("application", "39a2963a-...", "applied", "2026-10-20")
    mem.remember("preference", "location", "Seattle", "2026-10-25")
    print(mem.render())                               # text block for a prompt

Two kinds of memory:

  Facts    one row per fact: kind (application, rejected, contact,
           preference, note), key, value, and the date it was true. Facts
           with the same kind and key are one slot: the newest fact is
           active, and older ones are kept with status "replaced" and a
           pointer to the fact that replaced them.
  Turns    the raw conversation, per session. ``session_context`` returns
           the turns that fit a token budget; once a session is longer,
           its older turns are replaced by a saved summary.

Everything is on disk, so memory survives a restart: a new process that
opens the same file sees the same facts.
"""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

MEMORY_DB = Path(__file__).parent / "data" / "memory.db"
KINDS = ("application", "rejected", "contact", "preference", "note")
CONTEXT_BUDGET_TOKENS = 1500
# How many of the newest turns always stay word for word, whatever the budget.
KEEP_RECENT_TURNS = 4

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student TEXT,
    kind TEXT,
    key TEXT,
    value TEXT,
    recorded_at TEXT,
    source TEXT,
    status TEXT,
    replaced_by INTEGER
);
CREATE TABLE IF NOT EXISTS turns (
    session_id TEXT,
    turn INTEGER,
    role TEXT,
    text TEXT,
    recorded_at TEXT,
    PRIMARY KEY (session_id, turn)
);
CREATE TABLE IF NOT EXISTS summaries (
    session_id TEXT,
    through_turn INTEGER,
    text TEXT,
    PRIMARY KEY (session_id, through_turn)
);
"""


def estimate_tokens(text: str) -> int:
    """estimate_tokens - a rough token count: about 4 characters per token.

    Parameters:
        text (str): Any text.

    Returns:
        int: ``len(text) // 4``, at least 1 for non-empty text. Close enough
        to decide when to summarize, with no tokenizer call.
    """
    return max(1, len(text) // 4) if text else 0


def llm_summarize(text: str) -> str:
    """llm_summarize - summarize older conversation turns with one model call.

    Parameters:
        text (str): The turns to summarize, one per line.

    Returns:
        str: A short list of the facts and decisions in those turns.
    """
    from graph import MODEL, TEMPERATURE
    from llm import complete_with_usage
    prompt = ("Summarize this earlier conversation between a student and an internship "
              "assistant in at most 8 short bullet points. Keep every concrete fact: "
              "applications, rejected roles or companies, contacts and dates, and "
              "preferences (if a preference changed, keep only the newest one). "
              "Do not add anything that is not in the text.\n\n" + text)
    return complete_with_usage(prompt, temperature=TEMPERATURE, model=MODEL)[0]


class Memory:
    """Memory - facts and conversation turns for one student, in one SQLite file.

    Description:
        Every method opens the file, does its work, and commits, so two
        processes (or a restart) always see the same state.
    """

    def __init__(self, path: Path | str = MEMORY_DB, student: str = "default"):
        """__init__ - open (or create) the memory file.

        Parameters:
            path (Path | str): The SQLite file.
            student (str): Whose memory this is; facts are kept per student.
        """
        self.path = Path(path)
        self.student = student
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        """_connect - a connection whose rows can be read by column name."""
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    # ---------- facts ----------

    def remember(self, kind: str, key: str, value, recorded_at: str | None = None,
                 source: str | None = None) -> int:
        """remember - save one fact; the newest fact for a (kind, key) wins.

        Parameters:
            kind (str): One of ``KINDS``.
            key (str): What the fact is about, e.g. a listing_id for an
                application, "location" for a preference, a name for a contact.
            value: The fact; dicts and lists are stored as JSON.
            recorded_at (str | None): When it was true (ISO date or time);
                default now (UTC).
            source (str | None): Where it came from, e.g. "session 3".

        Returns:
            int: The new fact's id.

        Raises:
            ValueError: If ``kind`` is not in ``KINDS``.

        Description:
            If an active fact already fills the same (kind, key), the one
            with the later ``recorded_at`` stays active and the other is
            marked "replaced" with ``replaced_by`` set. So a fact that
            arrives late but is older (out of order) does not overwrite a
            newer one. Nothing is ever deleted, so the history can be shown.
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        recorded_at = recorded_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        stored = value if isinstance(value, str) else json.dumps(value)
        with self._connect() as conn:
            current = conn.execute(
                "SELECT fact_id, recorded_at FROM facts WHERE student = ? AND kind = ? "
                "AND key = ? AND status = 'active'", (self.student, kind, key)).fetchone()
            new_is_newer = current is None or recorded_at >= current["recorded_at"]
            cursor = conn.execute(
                "INSERT INTO facts (student, kind, key, value, recorded_at, source, status, "
                "replaced_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (self.student, kind, key, stored, recorded_at, source,
                 "active" if new_is_newer else "replaced",
                 None if new_is_newer else current["fact_id"]))
            if current is not None and new_is_newer:
                conn.execute("UPDATE facts SET status = 'replaced', replaced_by = ? "
                             "WHERE fact_id = ?", (cursor.lastrowid, current["fact_id"]))
            return cursor.lastrowid

    def facts(self, kind: str | None = None, include_replaced: bool = False) -> list[dict]:
        """facts - the stored facts, oldest first.

        Parameters:
            kind (str | None): Only this kind, or all kinds.
            include_replaced (bool): Also return facts that were replaced.

        Returns:
            list[dict]: Fact rows (``fact_id``, ``kind``, ``key``,
            ``value``, ``recorded_at``, ``source``, ``status``,
            ``replaced_by``).
        """
        sql = "SELECT * FROM facts WHERE student = ?"
        params: list = [self.student]
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        if not include_replaced:
            sql += " AND status = 'active'"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql + " ORDER BY recorded_at, fact_id", params)]

    def get(self, kind: str, key: str) -> str | None:
        """get - the active value for (kind, key), or None."""
        for fact in self.facts(kind):
            if fact["key"] == key:
                return fact["value"]
        return None

    def keys(self, kind: str) -> list[str]:
        """keys - the keys of every active fact of one kind, e.g. applied listing_ids."""
        return [f["key"] for f in self.facts(kind)]

    def render(self, as_of: str | None = None) -> str:
        """render - the active facts as a short text block for a prompt.

        Parameters:
            as_of (str | None): Today's date, shown so the model can work
                out "two weeks ago".

        Returns:
            str: One line per active fact, grouped by kind, each with its
            date, e.g. ``- [2026-10-25] location: Seattle``; or a line
            saying there is no memory yet.
        """
        lines = [f"What I remember about this student (today is {as_of}):" if as_of
                 else "What I remember about this student:"]
        for kind in KINDS:
            facts = self.facts(kind)
            if facts:
                lines.append(f"{kind}:")
                lines += [f"- [{f['recorded_at'][:10]}] {f['key']}: {f['value']}" for f in facts]
        return "\n".join(lines) if len(lines) > 1 else "No saved memory for this student."

    # ---------- conversation turns ----------

    def add_turn(self, session_id: str, role: str, text: str,
                 recorded_at: str | None = None) -> int:
        """add_turn - append one conversation turn to a session.

        Parameters:
            session_id (str): The session.
            role (str): "user" or "assistant".
            text (str): What was said.
            recorded_at (str | None): When; default now (UTC).

        Returns:
            int: The turn number, from 1.
        """
        recorded_at = recorded_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            last = conn.execute("SELECT MAX(turn) FROM turns WHERE session_id = ?",
                                (session_id,)).fetchone()[0] or 0
            conn.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)",
                         (session_id, last + 1, role, text, recorded_at))
            return last + 1

    def turns(self, session_id: str) -> list[dict]:
        """turns - every turn of a session, in order."""
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY turn", (session_id,))]

    def session_context(self, session_id: str, budget_tokens: int = CONTEXT_BUDGET_TOKENS,
                        summarize=llm_summarize) -> str:
        """session_context - the session's history as text that fits a token budget.

        Parameters:
            session_id (str): The session.
            budget_tokens (int): The most tokens (``estimate_tokens``) the
                history may use.
            summarize (callable): Turns text -> summary text; the default
                makes one model call. Tests pass a stand-in.

        Returns:
            str: All turns, one per line, when they fit. Otherwise a summary
            of the older turns followed by the newest turns word for word.

        Description:
            Newest turns are kept first: turns are taken from the end until
            the next one would pass half the budget, but at least
            ``KEEP_RECENT_TURNS``. Everything before them is summarized once
            and the summary is saved under the last turn it covers, so the
            same context does not pay for a second summary. Summaries are
            not summarized again; each covers turns 1..n directly.
        """
        turns = self.turns(session_id)
        lines = [f"[{t['recorded_at'][:10]}] {t['role']}: {t['text']}" for t in turns]
        if estimate_tokens("\n".join(lines)) <= budget_tokens:
            return "\n".join(lines)

        keep, used = 0, 0
        for line in reversed(lines):
            cost = estimate_tokens(line)
            if keep >= KEEP_RECENT_TURNS and used + cost > budget_tokens // 2:
                break
            keep, used = keep + 1, used + cost
        older, recent = lines[:len(lines) - keep], lines[len(lines) - keep:]
        through = len(older)
        if not older:
            return "\n".join(recent)
        with self._connect() as conn:
            row = conn.execute("SELECT text FROM summaries WHERE session_id = ? AND "
                               "through_turn = ?", (session_id, through)).fetchone()
            if row:
                summary = row["text"]
            else:
                summary = summarize("\n".join(older))
                conn.execute("INSERT OR REPLACE INTO summaries VALUES (?, ?, ?)",
                             (session_id, through, summary))
        return f"Summary of turns 1-{through}:\n{summary}\n\nRecent turns:\n" + "\n".join(recent)
