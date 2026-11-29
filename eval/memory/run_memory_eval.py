"""
run_memory_eval.py - run the F2 memory tasks in three modes and grade each answer.

    uv run python eval/memory/run_memory_eval.py --run-name f2-dev-1
    uv run python eval/memory/run_memory_eval.py --modes memory --only mem_03 --no-cache

Modes (what the model is given about earlier sessions):
    none     nothing; only today's request and candidates
    full     every earlier turn, word for word ("all prior text")
    memory   only the facts memory.py kept: a fresh Memory file is filled
             with each turn's saved fact, in order, then ``render`` is used

Each task makes one model call per mode, with the same prompt apart from
that context. The answer is JSON (see ``answer_format`` in tasks.json) and
is graded by plain-Python checks. Evidence is saved per task in
eval/results/memory/<run_name>/<mode>/<task_id>.json.

This tests memory on its own, before A6 wires it into graph.run; the agent
version of the same comparison runs after A6.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from graph import MODEL, TEMPERATURE, extract_json  # noqa: E402
from llm import complete_with_usage  # noqa: E402
from memory import Memory, estimate_tokens  # noqa: E402

TASKS = ROOT / "eval" / "memory" / "tasks.json"
RESULTS = ROOT / "eval" / "results" / "memory"
MODES = ("none", "full", "memory")
SYSTEM = "You are an internship assistant for one student. Answer only from what you are given."


def build_context(task: dict, mode: str) -> str:
    """build_context - what the model is told about earlier sessions in one mode.

    Parameters:
        task (dict): A task from tasks.json.
        mode (str): "none", "full", or "memory".

    Returns:
        str: The context text ("" for none).

    Description:
        For "memory" a new temporary database is used per task, so tasks
        cannot see each other's facts. Turns without a ``fact`` are small
        talk the tools would not have saved, so memory mode never sees them.
    """
    if mode == "none":
        return ""
    if mode == "full":
        return "Earlier conversation:\n" + "\n".join(
            f"[{t['date']}] {t['role']}: {t['text']}" for t in task["history"])
    with tempfile.TemporaryDirectory() as folder:
        mem = Memory(Path(folder) / "memory.db")
        for turn in task["history"]:
            if turn.get("fact"):
                fact = turn["fact"]
                mem.remember(fact["kind"], fact["key"], fact["value"], turn["date"])
        return mem.render(as_of=task["as_of"])


def build_prompt(task: dict, context: str) -> str:
    """build_prompt - the full prompt for one task, given a mode's context."""
    candidates = json.dumps(task["candidates"], indent=2) if task["candidates"] else "(none)"
    return f"""Today's date: {task['as_of']}

{context or 'You have no information from earlier sessions.'}

Candidate listings (from the search tools):
{candidates}

Student's request:
{task['request']}

Return exactly one JSON object:
{{"answer": "<short answer>", "listing_ids": ["<ids from the candidates you recommend>"],
  "names": ["<companies, people, or roles your answer points to>"],
  "verdict": "yes" | "no" | null}}
Use "verdict" only for a yes/no question. Use only the information above."""


def grade(expected: dict, answer: dict) -> dict:
    """grade - apply a task's checks to the parsed answer.

    Parameters:
        expected (dict): The task's ``expected`` checks.
        answer (dict): The parsed JSON answer.

    Returns:
        dict: check name -> {"status": "pass"|"fail", "reason"}.

    Description:
        Names and text are compared case-insensitively by substring, so
        "Dana Lee (IMC)" counts as "Dana Lee".
    """
    ids = [str(x) for x in answer.get("listing_ids") or []]
    names = [str(x).lower() for x in answer.get("names") or []]
    text = (str(answer.get("answer") or "") + " " + " ".join(names)).lower()

    def has_name(n: str) -> bool:
        return any(n.lower() in x for x in names)

    results = {}
    for key, want in expected.items():
        if key == "must_include_ids_any":
            ok = any(i in ids for i in want)
        elif key == "must_not_include_ids":
            ok = not any(i in ids for i in want)
        elif key == "must_include_names_any":
            ok = any(has_name(n) for n in want)
        elif key == "must_include_names_all":
            ok = all(has_name(n) for n in want)
        elif key == "must_not_include_names":
            ok = not any(has_name(n) for n in want)
        elif key == "first_name_any":
            ok = bool(names) and any(n.lower() in names[0] for n in want)
        elif key == "names_count":
            ok = len(names) == want
        elif key == "must_mention_any":
            ok = any(w.lower() in text for w in want)
        elif key == "verdict":
            ok = str(answer.get("verdict") or "").lower() == want
        else:
            raise ValueError(f"unknown memory check {key!r}")
        results[key] = {"status": "pass" if ok else "fail",
                        "reason": f"want {want!r}; got ids={ids}, names={names}, "
                                  f"verdict={answer.get('verdict')!r}"}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the F2 memory tasks in three modes.")
    parser.add_argument("--run-name", default=datetime.now().strftime("memory-%Y%m%d-%H%M%S"))
    parser.add_argument("--modes", nargs="*", default=list(MODES), choices=MODES)
    parser.add_argument("--only", nargs="*", help="task ids to run (default: all)")
    parser.add_argument("--no-cache", action="store_true", help="skip saved model answers")
    args = parser.parse_args()
    if args.no_cache:
        os.environ["LLM_CACHE"] = "0"

    tasks = [t for t in json.loads(TASKS.read_text())["tasks"]
             if not args.only or t["id"] in args.only]
    table = {}
    for mode in args.modes:
        out_dir = RESULTS / args.run_name / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        passed, context_tokens = 0, 0
        for task in tasks:
            context = build_context(task, mode)
            prompt = build_prompt(task, context)
            record = {"task_id": task["id"], "mode": mode, "model": MODEL, "temperature": TEMPERATURE,
                      "run_date": date.today().isoformat(), "context": context,
                      "context_tokens_est": estimate_tokens(context), "prompt": prompt}
            try:
                raw, usage = complete_with_usage(prompt, system=SYSTEM, temperature=TEMPERATURE,
                                                 model=MODEL)
                answer = extract_json(raw)
                answer = answer if isinstance(answer, dict) else {}
                checks = grade(task["expected"], answer)
                record.update(output=raw, answer=answer, usage=usage, checks=checks, error=None)
            except (RuntimeError, ValueError) as error:
                checks = {}
                record.update(output=None, answer=None, checks={}, error=str(error))
            record["passed"] = bool(checks) and all(c["status"] == "pass" for c in checks.values())
            passed += record["passed"]
            context_tokens += record["context_tokens_est"]
            (out_dir / f"{task['id']}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
            fails = [k for k, c in checks.items() if c["status"] == "fail"]
            print(f"{mode:<7} {task['id']}  {'PASS' if record['passed'] else 'FAIL'}"
                  f"{'  ' + record['error'] if record['error'] else ''}"
                  f"{'  failed: ' + ', '.join(fails) if fails else ''}")
        table[mode] = (passed, len(tasks), context_tokens / max(1, len(tasks)))

    print(f"\n{'mode':<8}{'passed':>10}{'avg context tokens':>22}")
    for mode, (passed, n, tokens) in table.items():
        print(f"{mode:<8}{passed:>5}/{n:<4}{tokens:>18.0f}")


if __name__ == "__main__":
    main()
