"""
test_memory.py - tests for memory.py (no model calls).

    uv run pytest eval/memory/test_memory.py -q
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from memory import Memory  # noqa: E402


def test_survives_restart(tmp_path):
    """A fact saved by one process is read by a brand-new process."""
    db = tmp_path / "memory.db"
    save = ("from memory import Memory; Memory(r'%s').remember('application', 'abc', 'applied', "
            "'2026-10-20')" % db)
    load = "from memory import Memory; print(Memory(r'%s').get('application', 'abc'))" % db
    subprocess.run([sys.executable, "-c", save], cwd=ROOT, check=True)
    out = subprocess.run([sys.executable, "-c", load], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout.strip()
    assert out == "applied"


def test_newest_fact_wins_and_old_is_kept(tmp_path):
    mem = Memory(tmp_path / "m.db")
    first = mem.remember("preference", "location", "New York", "2026-10-10")
    second = mem.remember("preference", "location", "Seattle", "2026-10-25")
    assert mem.get("preference", "location") == "Seattle"
    history = mem.facts("preference", include_replaced=True)
    old = [f for f in history if f["fact_id"] == first][0]
    assert old["status"] == "replaced" and old["replaced_by"] == second


def test_out_of_order_older_fact_does_not_overwrite(tmp_path):
    mem = Memory(tmp_path / "m.db")
    mem.remember("contact", "Dana Lee", "last contact 2026-10-28", "2026-10-28")
    mem.remember("contact", "Dana Lee", "last contact 2026-10-12", "2026-10-12")
    assert mem.get("contact", "Dana Lee") == "last contact 2026-10-28"


def test_students_are_separate(tmp_path):
    Memory(tmp_path / "m.db", "a").remember("rejected", "Sigma Computing", "not interested")
    assert Memory(tmp_path / "m.db", "b").facts() == []


def test_long_session_is_summarized_once(tmp_path):
    mem = Memory(tmp_path / "m.db")
    for i in range(40):
        mem.add_turn("s1", "user", f"turn {i}: " + "words " * 30, "2026-10-01")
    calls = []

    def fake_summary(text):
        calls.append(text)
        return "- earlier facts"

    context = mem.session_context("s1", budget_tokens=400, summarize=fake_summary)
    assert context.startswith("Summary of turns 1-")
    assert "turn 39:" in context and "turn 0:" not in context
    mem.session_context("s1", budget_tokens=400, summarize=fake_summary)
    assert len(calls) == 1          # the saved summary is reused


def test_short_session_is_not_summarized(tmp_path):
    mem = Memory(tmp_path / "m.db")
    mem.add_turn("s1", "user", "hello", "2026-10-01")
    assert mem.session_context("s1", summarize=lambda t: 1 / 0) == "[2026-10-01] user: hello"
